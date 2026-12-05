"""Pull the raw Lichess months, September and August 2026 (about 59 GB), from our server into data/00_raw/.
A month that is already here is skipped. Needs the keys of our server in .env.

Usage:  uv run python pull_raw_data.py
"""
import importlib
import logging

storage = importlib.import_module("src.01_selection.raw.storage")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for month in ["2026-09", "2026-08"]:
        storage.download(month, source="server")


if __name__ == "__main__":
    main()
