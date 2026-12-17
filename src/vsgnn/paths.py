"""Where generated data and training runs live: always OUTSIDE the repo.

    data_dir()   simulation data   default ../vsgnn_data   override $VSGNN_DATA_DIR
    runs_dir()   training runs     default ../vsgnn_runs   override $VSGNN_RUNS_DIR

The defaults are two folders beside the repo. An explicit directory (the config's
``storage.data_dir`` / ``storage.runs_dir``) wins over the environment variable, which wins over
the default. A directory that resolves inside the repo is refused. Nothing is created here: the
code that writes creates its own folder.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PARENT_DIR = REPO_ROOT.parent

#: Processed ground-motion records (H1, H2, V at dt 5 ms), in this repo.
RECORDS_DIR = REPO_ROOT / "data" / "seismic_records" / "processed"


def outside_repo(path: str | os.PathLike, what: str) -> pathlib.Path:
    """``path`` resolved, or a ValueError if it lies inside the repo: generated data and model
    weights never do. ``what`` names the thing for the message."""
    resolved = pathlib.Path(path).expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ValueError(f"{what} must lie outside the repo ({REPO_ROOT}), got {resolved}")
    return resolved


def commit() -> str | None:
    """Short hash of the repo's HEAD, with "+" if the tree has uncommitted changes; None where
    git cannot say. Stamped on result files and on a generated data set."""
    def git(*arguments):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *arguments], capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def data_dir(explicit: str | os.PathLike | None = None) -> pathlib.Path:
    """The folder that holds generated simulation data."""
    chosen = explicit or os.environ.get("VSGNN_DATA_DIR") or PARENT_DIR / "vsgnn_data"
    return outside_repo(chosen, "the data directory")


def runs_dir(explicit: str | os.PathLike | None = None) -> pathlib.Path:
    """The folder that holds training runs, check logs and the hardware check."""
    chosen = explicit or os.environ.get("VSGNN_RUNS_DIR") or PARENT_DIR / "vsgnn_runs"
    return outside_repo(chosen, "the runs directory")
