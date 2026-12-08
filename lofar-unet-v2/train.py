#!/usr/bin/env python
"""Train the Siamese U-Net detector (thin CLI over lofar_unet.training.engine).

Examples:
    # Cluster (real backgrounds from configs/default.yaml):
    python train.py --mode high_time --alpha 0.5 --margin 1.0

    # Anywhere (synthetic backgrounds, quick smoke run to /tmp):
    python train.py --mode high_time --synthetic --epochs-stage1 2 --epochs-stage2 2 \
        --samples-per-epoch 64 --n-val 64 --n-eval 128 --num-workers 0 \
        --runs-dir /tmp/lofar-smoke --run-id smoke

    # Three seeds of one configuration, then a table of mean and spread:
    python train.py --mode high_time --seeds 0 1 2 && python summarize.py

    # Continue a run that was interrupted (settings come from the run itself):
    python train.py --resume latest
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

try:
    import lofar_unet  # noqa: F401
except ModuleNotFoundError:  # allow running without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lofar_unet.checkpoint import RESUME_FILENAME, resolve_run
from lofar_unet.config import apply_cli_overrides, load_config
from lofar_unet.training.engine import resume, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", type=str, default=None, help="Mode to train (default: all modes).")
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config override file.")
    parser.add_argument("--runs-dir", dest="runs_dir", type=str, default=None,
                        help="Override paths.training_runs output directory.")
    parser.add_argument("--run-id", dest="run_id", type=str, default=None, help="Custom run name prefix.")
    parser.add_argument("--resume", type=str, default=None, metavar="RUN",
                        help="Continue an interrupted run: dir path, run number, prefix, or 'latest'.")

    parser.add_argument("--alpha", type=float, default=None, help="Weight of the embedding loss.")
    parser.add_argument("--margin", type=float, default=None, help="Contrastive margin, must be in (0, 2).")
    parser.add_argument("--loss", type=str, choices=["contrastive", "infonce"], default=None)
    parser.add_argument("--temperature", type=float, default=None, help="InfoNCE temperature.")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--epochs-stage1", type=int, default=None)
    parser.add_argument("--epochs-stage2", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--n-val", dest="n_val", type=int, default=None)
    parser.add_argument("--n-eval", dest="n_eval", type=int, default=None)
    parser.add_argument("--val-fraction", dest="val_fraction", type=float, default=None)

    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Train once per seed (replaces --seed).")
    parser.add_argument("--num-workers", dest="num_workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="cuda | mps | cpu (default: auto).")
    parser.add_argument("--synthetic", action="store_true", default=None, help="Force synthetic backgrounds.")
    parser.add_argument("--compile", action="store_true", default=None, help="Enable torch.compile.")
    return parser


def main() -> None:
    parser = build_parser()
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    config_path = args.pop("config")
    runs_dir = args.pop("runs_dir")
    resume_run = args.pop("resume")
    seeds = args.pop("seeds")

    config = load_config(config_path)
    if runs_dir is not None:
        config = dataclasses.replace(config, paths=dataclasses.replace(config.paths, training_runs=runs_dir))

    if resume_run is not None:
        if mode is not None or seeds is not None or any(value is not None for value in args.values()):
            parser.error(
                "--resume continues a run with its saved settings; only --config and --runs-dir can be combined with it."
            )
        run_dir, _ = resolve_run(Path(config.paths.training_runs), resume_run, pattern=RESUME_FILENAME)
        results = [resume(config, run_dir)]
    else:
        config = apply_cli_overrides(config, **args)
        if mode is not None and mode not in config.modes:
            raise SystemExit(f"Unknown mode '{mode}'. Available: {', '.join(config.modes)}")
        base_run_id = config.train.run_id
        results = []
        for m in [mode] if mode else list(config.modes):
            for seed in seeds or [config.train.seed]:
                run_id = f"{base_run_id}_s{seed}" if seeds and base_run_id else base_run_id
                results.append(train(apply_cli_overrides(config, seed=seed, run_id=run_id), m))

    print("\n" + "=" * 70)
    for res in results:
        metrics = res["final_metrics"]
        print(
            f"{res['mode']:>10}: final AUC={metrics['auc']:.4f} pAUC={metrics['pauc']:.4f} | "
            f"best val pAUC={res['best_val_pauc']:.4f} | {res['run_dir']}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
