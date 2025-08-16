from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# Ensure we can import the competition's root-level `utils.py`
from common.path_bootstrap import ensure_project_root_on_sys_path

ensure_project_root_on_sys_path()


def main() -> int:
    parser = argparse.ArgumentParser(description="Project runner")
    parser.add_argument(
        "--config",
        type=str,
        default="config/run.yaml",
        help="Path to configuration YAML",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"Config not found: {cfg_path}", file=sys.stderr)
        return 1

    with cfg_path.open("r") as f:
        config = yaml.safe_load(f)

    print("Loaded config keys:", list(config.keys()))
    print("Environment bootstrap OK. (Root `utils.py` importable)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
