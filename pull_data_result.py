"""Pull our prepared data and results from our server into data/: steps 01_selection to 05_evaluation, about 22 GB.
A file that is already here and the same is skipped, so a stopped pull continues.

Usage:  uv run python pull_data_result.py
"""
from src.common.server import client, download, manifest


def main():
    s3, bucket = client()
    steps = sorted({name.split("/")[0] for name in manifest(s3, bucket)["files"]})
    download(steps)


if __name__ == "__main__":
    main()
