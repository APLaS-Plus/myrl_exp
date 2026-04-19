from __future__ import annotations

import sys
from pathlib import Path


def _prepare_python_path() -> None:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))


_prepare_python_path()

from atari.config.task_catalog import TASK_CATALOG  # noqa: E402


def main() -> None:
    for task, env_id in TASK_CATALOG.items():
        print(f"{task}: {env_id}")


if __name__ == "__main__":
    main()
