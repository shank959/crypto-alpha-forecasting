from __future__ import annotations

import sys
from pathlib import Path


def ensure_project_root_on_sys_path() -> None:
    """Append the repository root to sys.path so top-level `utils.py` is importable.

    Appending ensures local `repo/utils.py` remains the default import, with
    the workspace root as a fallback.
    """
    repo_dir = Path(__file__).resolve().parents[1]
    project_root = repo_dir.parent
    root_str = str(project_root)
    if root_str not in sys.path:
        sys.path.append(root_str)


# Optionally call on import for convenience
ensure_project_root_on_sys_path()
