#!/usr/bin/env python
"""Hyperparameter tuning with Optuna (TPE sampler + median pruning).

Replaces the v1 grid search that ran train.py in subprocesses and regex-scraped
stdout/report.txt. The objective calls the training engine in-process and
maximises the held-out validation partial AUC (FPR <= 5%); bad trials are
stopped per epoch. The study is stored in SQLite, so re-running the command
resumes where it left off. The default study name carries the data-generator
version, so trials scored on differently generated data never share a study.

Example (local smoke):
    python tune.py --mode high_time --trials 3 --synthetic --runs-dir /tmp/lofar-tune \
        --epochs-stage1 2 --epochs-stage2 3 --samples-per-epoch 64 --n-val 64 --num-workers 0
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

try:
    import lofar_unet  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import optuna

from lofar_unet.config import apply_cli_overrides, load_config
from lofar_unet.data.injections import GENERATOR_VERSION
from lofar_unet.training.engine import train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", type=str, default="high_time")
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--runs-dir", dest="runs_dir", type=str, default=None,
                        help="Override paths.training_runs output directory.")
    parser.add_argument("--storage", type=str, default=None,
                        help="Optuna storage URL (default: sqlite:///<training_runs>/optuna.db).")
    parser.add_argument("--study-name", type=str, default=None)
    # Reduced per-trial budget (pruning handles the rest)
    parser.add_argument("--epochs-stage1", type=int, default=6)
    parser.add_argument("--epochs-stage2", type=int, default=10)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-val", dest="n_val", type=int, default=None)
    parser.add_argument("--n-eval", dest="n_eval", type=int, default=256)
    parser.add_argument("--num-workers", dest="num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true", default=None)
    return parser


def main() -> None:
    args = vars(build_parser().parse_args())
    mode = args.pop("mode")
    n_trials = args.pop("trials")
    config_path = args.pop("config")
    runs_dir = args.pop("runs_dir")
    storage = args.pop("storage")
    study_name = args.pop("study_name") or f"lofar-unet-{mode}-gen{GENERATOR_VERSION}"

    base_config = load_config(config_path)
    if runs_dir is not None:
        base_config = dataclasses.replace(
            base_config, paths=dataclasses.replace(base_config.paths, training_runs=runs_dir)
        )
    if mode not in base_config.modes:
        raise SystemExit(f"Unknown mode '{mode}'. Available: {', '.join(base_config.modes)}")
    base_config = apply_cli_overrides(base_config, patience=10_000, **args)  # pruner handles early stops

    runs_root = Path(base_config.paths.training_runs)
    runs_root.mkdir(parents=True, exist_ok=True)
    storage = storage or f"sqlite:///{runs_root / 'optuna.db'}"

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=base_config.train.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=4),
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        trial_config = apply_cli_overrides(
            base_config,
            alpha=trial.suggest_float("alpha", 0.05, 2.0, log=True),
            margin=trial.suggest_float("margin", 0.2, 1.5),
            lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            run_id=f"{study_name}_trial{trial.number:03d}",
        )
        pruned = False

        def epoch_callback(epoch: int, val_pauc: float) -> bool:
            nonlocal pruned
            trial.report(val_pauc, epoch)
            pruned = trial.should_prune()
            return pruned  # the engine stops, evaluates and cleans up before the trial is marked pruned

        result = train(trial_config, mode, epoch_callback=epoch_callback)
        if pruned:
            raise optuna.TrialPruned()
        return result["best_val_pauc"]

    study.optimize(objective, n_trials=n_trials)

    df = study.trials_dataframe()
    csv_path = runs_root / f"tuning_results_{study_name}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nTrial table written to {csv_path}")

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        print(f"\nBest trial #{study.best_trial.number}: val partial AUC = {study.best_value:.4f}")
        for key, value in study.best_params.items():
            print(f"  {key} = {value:.5g}")
        if len(completed) >= 2:
            try:
                importances = optuna.importance.get_param_importances(study)
                print("\nParameter importances:")
                for key, value in importances.items():
                    print(f"  {key}: {value:.3f}")
            except Exception as exc:
                print(f"(param importances unavailable: {exc})")
    else:
        print("No completed trials.")


if __name__ == "__main__":
    main()
