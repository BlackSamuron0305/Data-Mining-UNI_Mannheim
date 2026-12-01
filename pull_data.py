"""Pull everything on our server into data/: steps 01_selection to 05_evaluation, checked file by file. A file that is
already here and the same is skipped, so a stopped pull continues.

The raw Lichess months (about 30 GB and 28 GB) are left out. To get them too, use the second RAW_MONTHS line below.

Usage:  uv run python pull_data.py
"""
import importlib

from src.common.server import client, download, manifest

RAW_MONTHS = []
# RAW_MONTHS = ["2026-09", "2026-08"]   # the raw months as well: remove the # at the start of this line


def main():
    s3, bucket = client()
    steps = sorted({name.split("/")[0] for name in manifest(s3, bucket)["files"]})
    download(steps)
    storage = importlib.import_module("src.01_selection.raw.storage")
    for month in RAW_MONTHS:
        storage.download(month)


if __name__ == "__main__":
    main()
