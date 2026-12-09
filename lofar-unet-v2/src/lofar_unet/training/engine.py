"""Training engine: two-stage curriculum, validation, checkpointing, calibration.

Public API:
    ``train(config, mode, epoch_callback=None) -> dict`` starts a run. It is
    used by the train.py CLI and called in-process by tune.py (Optuna), which
    receives the per-epoch validation score through ``epoch_callback``.
    ``resume(config, run_dir) -> dict`` continues an interrupted run from the
    ``last.pt`` written after every epoch, with the settings saved in it.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from ..checkpoint import RESUME_FILENAME, load_training_state, save_checkpoint, save_training_state
from ..config import Config, TrainConfig
from ..data.backgrounds import make_background
from ..data.datasets import EVAL_QUOTAS, TrainPairDataset, ValPairDataset
from ..losses import CombinedLoss
from ..models.unet import UNet
from ..reporting import (
    run_manifest,
    save_distance_histogram,
    save_loss_curves,
    save_mask_examples,
    save_roc_curve,
    write_report,
)
from ..utils import ModelEMA, format_time, get_device, seed_everything, setup_logger, worker_init_fn
from .calibration import fit_and_score
from .metrics import combined_feature_metrics, compute_metrics, evaluation_summary, per_case_metrics, snr_bin_edges

EpochCallback = Callable[[int, float], bool | None]


@dataclass(frozen=True)
class StageSpec:
    name: str
    epochs: int
    shared_background: bool
    lr: float
    hard_negative_end: float
    freeze_head_epochs: int


def _next_run_name(runs_root: Path, tag: str, mode: str) -> str:
    numbers = [
        int(m.group(1))
        for d in runs_root.iterdir()
        if d.is_dir() and (m := re.match(r"run_(\d+)", d.name))
    ]
    next_number = max(numbers) + 1 if numbers else 1
    return f"run_{next_number}_{tag}_{mode}"


def _warmup_cosine(total_steps: int, warmup_steps: int, floor: float = 0.05):
    """LR multiplier per optimiser step: linear warm-up, then cosine decay to ``floor``."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / (warmup_steps + 1)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

    return fn


def _set_projection_head_frozen(model: torch.nn.Module, frozen: bool) -> None:
    module = getattr(model, "_orig_mod", model)
    for p in module.projection_head.parameters():
        p.requires_grad_(not frozen)


def _train_one_epoch(
    model, dataloader, optimizer, scheduler, loss_fn, scaler, ema, device, use_amp, desc
) -> dict:
    """One pass over the loader. Returns mean losses, pairs seen and the time split.

    ``data_time_s`` is the time spent waiting for batches, ``step_time_s`` the
    time spent in the forward/backward/update.
    """
    model.train()
    sums = {"total": 0.0, "seg": 0.0, "embed": 0.0}
    data_time = step_time = 0.0
    n_batches = n_pairs = 0
    autocast_device = "cuda" if use_amp else "cpu"

    pbar = tqdm(dataloader, desc=desc, leave=False)
    t_mark = time.perf_counter()
    for img1, img2, mask1, mask2, labels in pbar:
        t_batch = time.perf_counter()
        data_time += t_batch - t_mark
        img1 = img1.to(device, non_blocking=True)
        img2 = img2.to(device, non_blocking=True)
        mask1 = mask1.to(device, non_blocking=True)
        mask2 = mask2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=autocast_device, enabled=use_amp):
            logits, z = model(torch.cat([img1, img2]))
            logits1, logits2 = logits.chunk(2)
            z1, z2 = z.chunk(2)
            total, seg, embed = loss_fn(logits1, mask1, logits2, mask2, z1, z2, labels)

        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model)

        sums["total"] += total.item()
        sums["seg"] += seg.item()
        sums["embed"] += embed.item()
        n_batches += 1
        n_pairs += labels.shape[0]
        pbar.set_postfix(loss=f"{total.item():.4f}")
        t_mark = time.perf_counter()
        step_time += t_mark - t_batch

    n_batches = max(1, n_batches)
    return {
        **{k: v / n_batches for k, v in sums.items()},
        "n_pairs": n_pairs,
        "data_time_s": data_time,
        "step_time_s": step_time,
    }


def _cache_pairs(dataset: ValPairDataset, batch_size: int, num_workers: int) -> TensorDataset:
    """Generate a fixed set once and keep (img1, img2, label) in memory, images as float16."""
    columns: list[list[torch.Tensor]] = [[], [], []]
    for img1, img2, _, _, labels, _ in DataLoader(dataset, batch_size=batch_size, num_workers=num_workers):
        for column, value in zip(columns, (img1.half(), img2.half(), labels)):
            column.append(value)
    return TensorDataset(*(torch.cat(column) for column in columns))


@torch.no_grad()
def _validation_distances(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """(distances, labels) of cached pairs from the embedding alone; validation needs no masks."""
    model.eval()
    all_d: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    for img1, img2, labels in loader:
        z1, z2 = model.embed(torch.cat([img1, img2]).to(device, dtype=torch.float32, non_blocking=True)).chunk(2)
        all_d.append(F.pairwise_distance(z1, z2).cpu().numpy())
        all_y.append(labels.numpy())
    return np.concatenate(all_d), np.concatenate(all_y)


@torch.no_grad()
def _evaluate(model, loader, device, collect_examples: int = 0):
    """Score the pairs of a ValPairDataset loader.

    Returns (distances, mask_agreements, snrs, labels, mask_examples); the
    agreement is the soft-IoU between the two frames' predicted signal masks
    (feature for the two-feature verifier, spike item 2.1).
    """
    model.eval()
    all_d: list[np.ndarray] = []
    all_a: list[np.ndarray] = []
    all_snr: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    examples: list[dict] = []

    for img1, img2, mask1, mask2, labels, snrs in loader:
        x = torch.cat([img1, img2]).to(device, non_blocking=True)
        logits, z = model(x)
        z1, z2 = z.chunk(2)
        d = F.pairwise_distance(z1, z2)

        probs = torch.sigmoid(logits)
        p1, p2 = probs.chunk(2)
        intersection = (p1 * p2).flatten(1).sum(dim=1)
        union = (p1 + p2 - p1 * p2).flatten(1).sum(dim=1)
        agreement = intersection / (union + 1e-6)

        all_d.append(d.cpu().numpy())
        all_a.append(agreement.cpu().numpy())
        all_snr.append(snrs.numpy())
        all_y.append(labels.numpy())

        if len(examples) < collect_examples:
            pred1 = p1.cpu()
            take = min(collect_examples - len(examples), img1.shape[0])
            for i in range(take):
                examples.append(
                    {
                        "img": img1[i, 0].numpy(),
                        "gt": mask1[i, 0].numpy(),
                        "pred": pred1[i, 0].numpy(),
                        "label": float(labels[i]),
                    }
                )

    return (
        np.concatenate(all_d),
        np.concatenate(all_a),
        np.concatenate(all_snr),
        np.concatenate(all_y),
        examples,
    )


def train(config: Config, mode: str, epoch_callback: EpochCallback | None = None) -> dict:
    """Train one mode end-to-end. Returns {run_dir, mode, best_val_pauc, final_metrics, breakdown}."""
    cfg = config.train
    runs_root = Path(config.paths.training_runs)
    runs_root.mkdir(parents=True, exist_ok=True)
    if cfg.run_id:
        run_name = f"{cfg.run_id}_{mode}"
    else:
        tag = f"A{cfg.alpha:g}_M{cfg.margin:g}_{cfg.loss}"
        run_name = _next_run_name(runs_root, tag, mode)
    return _run(config, mode, runs_root / run_name, epoch_callback, state=None)


def resume(config: Config, run_dir: Path) -> dict:
    """Continue an interrupted run from its last.pt, with the training settings saved in it."""
    state = load_training_state(run_dir)
    config = dataclasses.replace(config, train=TrainConfig(**state["config"]))
    return _run(config, state["mode"], run_dir, None, state)


def _run(
    config: Config, mode: str, run_dir: Path, epoch_callback: EpochCallback | None, state: dict | None
) -> dict:
    cfg = config.train
    mode_cfg = config.modes[mode]
    device = get_device(cfg.device)
    seed_everything(cfg.seed)

    run_name = run_dir.name
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(run_dir / "training_log.log", append=state is not None)
    logger.info(
        f"Run '{run_name}' | mode={mode} | device={device} | seed={cfg.seed}"
        + (f" | resuming after {state['global_epoch']} epochs" if state else "")
    )

    # --- Data ----------------------------------------------------------- #
    background = make_background(mode_cfg, synthetic=cfg.synthetic, logger=logger)
    if cfg.val_fraction > 0:
        bg_train, bg_val = background.split(cfg.val_fraction)
    else:
        logger.warning("val_fraction=0: validating on the training region (leakage!)")
        bg_train = bg_val = background
    for region in (bg_train, bg_val):
        if not region.can_sample(mode_cfg.frame_shape):
            raise ValueError(
                f"Background region '{region.name}' {region.shape} cannot fit frame "
                f"{mode_cfg.frame_shape}; adjust val_fraction or provide wider data."
            )
    logger.info(f"Backgrounds: train={bg_train.shape}, val={bg_val.shape} (frequency-split, no leakage)")

    effective_bs = min(cfg.batch_size, cfg.samples_per_epoch)
    val_dataset = ValPairDataset(
        num_samples=cfg.n_val,
        background=bg_val,
        frame_shape=mode_cfg.frame_shape,
        snr_range=cfg.snr_hard,
        seed=cfg.seed + 555,
        mask_peak_fraction=cfg.mask_peak_fraction,
    )
    t_val = time.perf_counter()
    val_loader = DataLoader(
        _cache_pairs(val_dataset, effective_bs, cfg.num_workers),
        batch_size=effective_bs,
        pin_memory=(device.type == "cuda"),
    )
    logger.info(f"Validation set: {cfg.n_val} pairs generated in {format_time(time.perf_counter() - t_val)}")

    # --- Model / loss / AMP --------------------------------------------- #
    raw_model = UNet().to(device)
    ema = ModelEMA(raw_model, decay=cfg.ema_decay)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if state:
        raw_model.load_state_dict(state["model"])
        ema.module.load_state_dict(state["ema"])
        ema.updates = state["ema_updates"]
        if state["scaler"]:  # empty when the run started without AMP
            scaler.load_state_dict(state["scaler"])
    model = raw_model
    if cfg.compile:
        try:
            model = torch.compile(raw_model)
            logger.info("Model compiled with torch.compile.")
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning(f"torch.compile failed ({exc}); continuing in eager mode.")

    loss_fn = CombinedLoss(alpha=cfg.alpha, margin=cfg.margin, loss_type=cfg.loss, temperature=cfg.temperature)

    stages = [
        StageSpec("stage1/shared-bg", cfg.epochs_stage1, True, cfg.lr, 0.0, 0),
        StageSpec(
            "stage2/independent-bg",
            cfg.epochs_stage2,
            False,
            cfg.lr * cfg.stage2_lr_factor,
            cfg.hard_negative_max_frac,
            cfg.freeze_head_epochs,
        ),
    ]

    hparams = dataclasses.asdict(cfg)
    base_meta = {"mode": mode, "frame_shape": list(mode_cfg.frame_shape), "hparams": hparams}
    ckpt_path = run_dir / f"model_{mode}.pt"

    history: list[dict] = state["history"] if state else []
    best_score = state["best_score"] if state else -float("inf")
    best_epoch = state["best_epoch"] if state else -1
    epochs_since_best = state["epochs_since_best"] if state else 0
    global_epoch = state["global_epoch"] if state else 0
    stop = state["stop"] if state else False
    start_stage, start_epoch = (state["stage_idx"], state["epoch"]) if state else (0, 0)
    history_path = run_dir / "history.jsonl"
    history_path.write_text("".join(json.dumps(row) + "\n" for row in history))
    steps_per_epoch = cfg.samples_per_epoch // effective_bs

    # --- Curriculum loop -------------------------------------------------- #
    for stage_idx in range(start_stage, len(stages)):
        if stop:
            break
        stage = stages[stage_idx]
        first_epoch = start_epoch if stage_idx == start_stage else 0
        logger.info(f"--- {stage.name}: {stage.epochs} epochs, lr={stage.lr:.2e} ---")
        dataset = TrainPairDataset(
            num_samples=cfg.samples_per_epoch,
            background=bg_train,
            frame_shape=mode_cfg.frame_shape,
            shared_background=stage.shared_background,
            total_epochs=stage.epochs,
            snr_start=cfg.snr_easy,
            snr_end=cfg.snr_hard,
            hard_negative_end=stage.hard_negative_end,
            augment=True,
            mask_peak_fraction=cfg.mask_peak_fraction,
            base_seed=cfg.seed + stage_idx * 1000,
        )
        optimizer = optim.AdamW(
            model.parameters(), lr=stage.lr, weight_decay=cfg.weight_decay, fused=(device.type == "cuda")
        )
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer, _warmup_cosine(stage.epochs * steps_per_epoch, cfg.warmup_epochs * steps_per_epoch)
        )
        if first_epoch > 0:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        else:
            epochs_since_best = 0  # patience counts epochs within a stage

        for epoch in range(first_epoch, stage.epochs):
            t_epoch = time.perf_counter()
            dataset.set_epoch(epoch)
            _set_projection_head_frozen(model, epoch < stage.freeze_head_epochs)

            generator = torch.Generator().manual_seed(cfg.seed * 100_000 + global_epoch)
            dataloader = DataLoader(
                dataset,
                batch_size=effective_bs,
                shuffle=False,  # generative dataset: indices carry no information
                num_workers=cfg.num_workers,
                worker_init_fn=worker_init_fn,
                generator=generator,
                pin_memory=(device.type == "cuda"),
                persistent_workers=False,  # workers must see per-epoch curriculum state
                drop_last=True,
            )
            desc = f"{stage.name} {epoch + 1}/{stage.epochs}"
            losses = _train_one_epoch(
                model, dataloader, optimizer, scheduler, loss_fn, scaler, ema, device, use_amp, desc
            )

            distances, labels = _validation_distances(ema.module, val_loader, device)
            val_metrics = compute_metrics(distances, labels)
            val_score = val_metrics["pauc"]

            row = {
                "epoch": global_epoch,
                "stage": stage.name,
                "loss_total": losses["total"],
                "loss_seg": losses["seg"],
                "loss_embed": losses["embed"],
                "lr": scheduler.get_last_lr()[0],
                "val_pauc": val_score,
                "val_auc": val_metrics["auc"],
                "snr_lo": dataset.snr_range[0],
                "snr_hi": dataset.snr_range[1],
                "hard_frac": dataset.hard_frac,
                "data_time_s": losses["data_time_s"],
                "step_time_s": losses["step_time_s"],
                "pairs_per_s": losses["n_pairs"] / (losses["data_time_s"] + losses["step_time_s"]),
                "epoch_time_s": time.perf_counter() - t_epoch,
            }
            history.append(row)
            with open(history_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

            logger.info(
                f"[{stage.name}] epoch {epoch + 1}/{stage.epochs} (global {global_epoch + 1}) | "
                f"total={row['loss_total']:.4f} seg={row['loss_seg']:.4f} embed={row['loss_embed']:.4f} | "
                f"val_pauc={val_score:.4f} val_auc={row['val_auc']:.4f} gap={val_metrics['separation_gap']:.4f} | "
                f"lr={row['lr']:.2e} snr=({row['snr_lo']:.1f},{row['snr_hi']:.1f}) hard={row['hard_frac']:.2f} | "
                f"data={row['data_time_s']:.1f}s step={row['step_time_s']:.1f}s ({row['pairs_per_s']:.0f} pairs/s)"
            )

            if np.isfinite(val_score) and val_score > best_score:
                best_score, best_epoch = val_score, global_epoch
                epochs_since_best = 0
                save_checkpoint(
                    ckpt_path,
                    ema.module.state_dict(),
                    {**base_meta, "calibration": None, "val_pauc": best_score, "epoch": best_epoch,
                     "created": datetime.now().isoformat(timespec="seconds")},
                )
                logger.info(f"New best val partial AUC {best_score:.4f} -> checkpoint saved.")
            else:
                epochs_since_best += 1

            if epoch_callback is not None and epoch_callback(global_epoch, float(val_score)):
                logger.info("Stop requested by callback.")
                stop = True
            if stage_idx == len(stages) - 1 and epochs_since_best >= cfg.patience:
                logger.info(f"Early stopping: no val partial AUC improvement in {cfg.patience} epochs.")
                stop = True

            global_epoch += 1
            save_training_state(
                run_dir,
                {
                    "mode": mode,
                    "config": hparams,
                    "model": raw_model.state_dict(),
                    "ema": ema.module.state_dict(),
                    "ema_updates": ema.updates,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "stage_idx": stage_idx,
                    "epoch": epoch + 1,
                    "global_epoch": global_epoch,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "epochs_since_best": epochs_since_best,
                    "stop": stop,
                    "history": history,
                },
            )
            if stop:
                break

    if not ckpt_path.exists():  # e.g. every epoch produced a NaN validation score
        logger.warning("No best checkpoint was saved during training; saving final EMA weights.")
        save_checkpoint(ckpt_path, ema.module.state_dict(),
                        {**base_meta, "calibration": None, "val_pauc": None, "epoch": global_epoch - 1,
                         "created": datetime.now().isoformat(timespec="seconds")})

    # --- Final evaluation + calibration on the best checkpoint ----------- #
    train_time = sum(row["epoch_time_s"] for row in history)
    logger.info(f"Training done ({format_time(train_time)}). Final evaluation of best checkpoint...")
    t_eval = time.perf_counter()
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_model = UNet().to(device)
    best_model.load_state_dict(payload["state_dict"])

    eval_dataset = ValPairDataset(
        num_samples=cfg.n_eval,
        background=bg_val,
        frame_shape=mode_cfg.frame_shape,
        snr_range=cfg.snr_hard,
        seed=cfg.seed + 999,  # disjoint from the model-selection val set
        mask_peak_fraction=cfg.mask_peak_fraction,
        quotas=EVAL_QUOTAS,
    )
    eval_loader = DataLoader(
        eval_dataset, batch_size=effective_bs, num_workers=cfg.num_workers, pin_memory=(device.type == "cuda")
    )
    distances, agreements, snrs, labels, examples = _evaluate(best_model, eval_loader, device, collect_examples=6)
    cases = np.array(eval_dataset.case_schedule)

    summary = evaluation_summary(distances, labels, snrs, cases, snr_bin_edges(cfg.snr_hard))
    final_metrics = {**compute_metrics(distances, labels), "auc_ci": summary["auc_ci"], "pauc_ci": summary["pauc_ci"]}
    calibrator, pair_calibrator, calibration_report = fit_and_score(distances, agreements, labels)
    if calibrator is None:
        logger.warning("Calibration could not be fitted (fewer than two pairs of one class).")
    breakdown = {
        "operating_points": summary["operating_points"],
        "per_case": per_case_metrics(distances, labels, cases),
        "combined_verifier": combined_feature_metrics(distances, agreements, labels),
        "calibration": calibration_report,
    }
    save_checkpoint(
        ckpt_path,
        best_model.state_dict(),
        {**base_meta,
         "calibration": calibrator.to_dict() if calibrator else None,
         "pair_calibration": pair_calibrator.to_dict() if pair_calibrator else None,
         "val_pauc": payload["val_pauc"],
         "epoch": payload["epoch"],
         "final_metrics": final_metrics,
         "created": datetime.now().isoformat(timespec="seconds")},
    )

    # --- Reports ---------------------------------------------------------- #
    margin_line = cfg.margin if cfg.loss == "contrastive" else None
    save_loss_curves(plot_dir / "loss_curves.png", history)
    save_distance_histogram(plot_dir / "distance_histogram.png", distances[labels == 1], distances[labels == 0], margin_line)
    if np.isfinite(final_metrics["auc"]):
        save_roc_curve(plot_dir / "roc_curve.png", distances, labels, final_metrics["auc"])
    save_mask_examples(plot_dir / "mask_examples.png", examples)
    write_report(
        run_dir, mode, run_name, hparams, final_metrics,
        extra={"best_val_pauc": payload["val_pauc"],
               "best_epoch": payload["epoch"],
               "epochs_run": global_epoch,
               "train_time_s": round(train_time, 1),
               "eval_time_s": round(time.perf_counter() - t_eval, 1),
               "device": str(device),
               "background": background.name,
               "calibrated": calibrator is not None},
        breakdown=breakdown,
        manifest=run_manifest(background, device),
    )
    (run_dir / RESUME_FILENAME).unlink(missing_ok=True)  # the run is complete

    powered = [point for point in breakdown["operating_points"] if point["powered"]]
    if powered:
        strictest = powered[-1]
        operating = f"FPR {strictest['fpr']:g}: recovered={strictest['tpr']:.4f} S/N@50%={strictest['snr50']:.1f}"
    else:
        operating = "eval set too small to resolve any target FPR"
    logger.info(
        f"Final: AUC={final_metrics['auc']:.4f} pAUC={final_metrics['pauc']:.4f} | {operating} | "
        f"artifacts in {run_dir}"
    )

    return {
        "run_dir": str(run_dir),
        "mode": mode,
        "best_val_pauc": float(best_score),
        "final_metrics": final_metrics,
        "breakdown": breakdown,
    }
