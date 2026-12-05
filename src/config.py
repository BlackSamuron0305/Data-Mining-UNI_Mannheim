"""Settings and paths shared by every script: the fixed settings of the method (src/settings.py), the folders of
data/ and the keys of our server (.env)."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from src.settings import SETTINGS

ROOT = Path(__file__).resolve().parents[1]
CFG: dict = SETTINGS
SEED: int = CFG["seed"]
# parallel processes: every core of this computer
WORKERS: int = int(os.environ.get("IE500_WORKERS") or os.cpu_count() or 1)
# IE500_MONTH picks another month for the download, the cleanup and the blunder rates, e.g. 2026-08
MONTH: str = os.environ.get("IE500_MONTH") or CFG["month"]
MONTH_NAMES = {"2026-08": "august", "2026-09": "september"}

# data/ has one folder per step: data/<step>/<folder>/<file>. Inside a step there is a folder per month (step 1) or
# per selection, and work/ for the files in between, which are never uploaded. IE500_SELECTION picks the selection
# that the steps after the selection use.
DATA = ROOT / "data"
RAW_DIR = DATA / "00_raw"
SELECTION_ROOT = DATA / "01_selection"
# the counts and blunder rates of the month
MONTH_DIR = SELECTION_ROOT / MONTH_NAMES[MONTH]
# the pool of games the selections draw from
POOL_DIR = SELECTION_ROOT / "work"
COMPARISON_DIR = SELECTION_ROOT / "comparison"
SELECTIONS = ["random", "stratified", "stratified_balanced"]
SELECTION = os.environ.get("IE500_SELECTION") or "stratified_balanced"
SELECTION_DIR = SELECTION_ROOT / SELECTION
PREPROCESSING_ROOT = DATA / "02_preprocessing"
PREPROCESSING_DIR = PREPROCESSING_ROOT / SELECTION
PREPROCESSING_WORK = PREPROCESSING_ROOT / "work" / SELECTION
# the Stockfish columns of every selection
STOCKFISH_DIR = PREPROCESSING_ROOT / "stockfish"
TRANSFORMATION_ROOT = DATA / "03_transformation"
TRANSFORMATION_DIR = TRANSFORMATION_ROOT / SELECTION
RUNS_ROOT = DATA / "04_data_mining"
RUNS_DIR = RUNS_ROOT / SELECTION
VALIDATION_DIR = DATA / "05_evaluation" / SELECTION
STEPS = ["01_selection", "02_preprocessing", "03_transformation"]
# the keys of a move table, which has one row per move
KEYS = ["game_id", "ply"]
TARGET = "blunder"
# the columns of a move table that are not features: its keys, its bucket and group, and the target
BOOKKEEPING = KEYS + ["bucket", "group", TARGET]
# the Stockfish columns; without them a table is the one without Stockfish
STOCKFISH_PREFIX = "sf_"


def log_path(step_root: Path, name: str) -> Path:
    """data/<step>/logs/<name>.log"""
    return step_root / "logs" / f"{name}.log"


S3_NAMES = ("LICHESS_S3_ENDPOINT", "LICHESS_S3_BUCKET", "LICHESS_S3_ACCESS_KEY", "LICHESS_S3_SECRET_KEY")


def dotenv() -> dict[str, str]:
    """The settings in the file .env at the root of the repository (empty if there is none)."""
    out = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                out[key.strip()] = value.strip()
    return out


def env(name: str) -> str | None:
    """An environment variable, else its value in .env, else None."""
    return os.environ.get(name) or dotenv().get(name) or None


def s3_settings() -> dict[str, str]:
    """Endpoint, bucket and keys of our server, from the environment or else from .env. Without keys the requests
    go unsigned, which works for a public bucket."""
    out = dotenv()
    for k in S3_NAMES:
        if os.environ.get(k):
            out[k] = os.environ[k]
    missing = [k for k in S3_NAMES[:2] if not out.get(k)]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not set: copy .env.example to .env")
    settings = {}
    for k in S3_NAMES:
        settings[k] = out.get(k) or ""
    return settings


def setup_log(path: Path) -> None:
    """Log to the screen and to `path` (overwritten)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(message)s", "%H:%M:%S")
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="w", encoding="utf-8")]
    for h in handlers:
        h.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
    for name in ("boto3", "botocore", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)
