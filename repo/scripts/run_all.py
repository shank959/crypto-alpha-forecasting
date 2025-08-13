from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from common.logging_utils import get_logger

logger = get_logger(__name__)


def _venv_python(repo_root: Path) -> str:
    cand = repo_root / ".venv" / "bin" / "python"
    return str(cand) if cand.exists() else "python3"


def _run(cmd: list[str], cwd: Path) -> None:
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def run_pipeline(config: str, steps: list[str], repo_root: Path) -> None:
    py = _venv_python(repo_root)

    if "phase2" in steps:
        _run([py, "-m", "features.dataset_builder", "--config", config], repo_root)

    if "phase3" in steps:
        _run([py, "-m", "features.feature_engineering", "--config", config], repo_root)

    if "externals" in steps:
        _run([py, "-m", "external_data.pipeline", "--config", config], repo_root)

    if "full_features" in steps:
        _run([py, "-m", "features.full_features", "--config", config], repo_root)

    if "train_xgb" in steps:
        _run(
            [
                py,
                "-m",
                "models.xgb_reg",
                "--config",
                config,
                "--data",
                "artifacts/phase5/full_features.parquet",
            ],
            repo_root,
        )

    if "train_lgbm_rank" in steps:
        _run(
            [
                py,
                "-m",
                "models.lgbm_rank",
                "--config",
                config,
                "--data",
                "artifacts/phase5/full_features.parquet",
            ],
            repo_root,
        )

    if "ensemble" in steps:
        _run([py, "-m", "models.ensemble", "--config", config], repo_root)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Phases 2–9 end-to-end")
    p.add_argument(
        "--config", required=True, help="Path to config YAML (e.g., repo/config/run.yaml)"
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Run all steps: phase2, phase3, externals, full_features, train_xgb, train_lgbm_rank, ensemble",
    )
    p.add_argument("--phase2", action="store_true")
    p.add_argument("--phase3", action="store_true")
    p.add_argument("--externals", action="store_true")
    p.add_argument("--full_features", action="store_true")
    p.add_argument("--train_xgb", action="store_true")
    p.add_argument("--train_lgbm_rank", action="store_true")
    p.add_argument("--ensemble", action="store_true")
    return p.parse_args()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    args = parse_args()
    if args.all:
        steps = [
            "phase2",
            "phase3",
            "externals",
            "full_features",
            "train_xgb",
            "train_lgbm_rank",
            "ensemble",
        ]
    else:
        steps = [
            s
            for s in [
                "phase2" if args.phase2 else None,
                "phase3" if args.phase3 else None,
                "externals" if args.externals else None,
                "full_features" if args.full_features else None,
                "train_xgb" if args.train_xgb else None,
                "train_lgbm_rank" if args.train_lgbm_rank else None,
                "ensemble" if args.ensemble else None,
            ]
            if s is not None
        ]
    if not steps:
        logger.info("No steps selected; use --all or individual flags")
        return

    logger.info("Selected steps: %s", ", ".join(steps))
    run_pipeline(args.config, steps, repo_root)
    logger.info("Pipeline complete")


if __name__ == "__main__":
    main()
