"""The raw month: download it (from Lichess, or our copy on our server for pull_raw_data.py) and read it frame by
frame. Used by download.py, pull_raw_data.py and the cleanup."""
from __future__ import annotations

import hashlib
import io
import logging
import time
import urllib.request
from collections.abc import Iterator
from compression import zstd
from pathlib import Path

from boto3.s3.transfer import TransferConfig

from src.common.server import client
from src.config import MONTH_NAMES, RAW_DIR, ROOT, env

log = logging.getLogger("storage")
# the first 4 bytes of every zstd frame, and of a frame without content (the last 4 bits may vary)
ZSTD_MAGIC = 0xFD2FB528
SKIPPABLE_MAGIC = 0x184D2A50
# Lichess's frames have a few MB; a frame not complete after 256 MB means a damaged file
MAX_FRAME = 1 << 28
BUFFER = 8 << 20
DOWNLOAD = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=16)
LICHESS_URL = "https://database.lichess.org/standard/"
# the name of a month's file, at Lichess and on our server
KEY = "lichess_db_standard_rated_{month}.pgn.zst"
SHA256_URL = LICHESS_URL + "sha256sums.txt"


def month_key(month: str) -> str:
    return KEY.format(month=month)


# Folder for a raw month on this computer: data/00_raw/<month>/, or LICHESS_LOCAL_DIR (.env) if set
def local_dir(month: str) -> Path:
    other = env("LICHESS_LOCAL_DIR")
    if not other:
        return RAW_DIR / MONTH_NAMES[month]
    folder = Path(other)
    if not folder.is_absolute():
        folder = ROOT / folder
    return folder


# The raw month on this computer, or None
def local_file(month: str) -> Path | None:
    path = local_dir(month) / month_key(month)
    if path.is_file():
        return path
    return None


# Checksum that Lichess publishes for a file (None if Lichess cannot be reached)
def lichess_sha256(name: str) -> str | None:
    try:
        with urllib.request.urlopen(SHA256_URL, timeout=30) as response:
            text = response.read().decode("utf-8")
    except OSError as err:
        log.warning("could not read %s (%s)", SHA256_URL, err)
        return None
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == name:
            return parts[0]
    return None


# Download a raw month from Lichess (slower than our server, but needs no key)
def download_from_lichess(name: str, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(LICHESS_URL + name, timeout=60) as response, open(tmp, "wb") as f:
        while chunk := response.read(BUFFER):
            f.write(chunk)
    tmp.replace(dst)


# Compare the file with Lichess's checksum and delete it if they differ
def check_sha256(name: str, dst: Path) -> None:
    h = hashlib.sha256()
    with open(dst, "rb") as f:
        while chunk := f.read(BUFFER):
            h.update(chunk)
    expected = lichess_sha256(name)
    if expected is None:
        log.warning("sha256 %s (not compared: no sum from Lichess)", h.hexdigest())
    elif h.hexdigest() != expected:
        dst.unlink()
        raise ValueError(f"{name}: the sha256 differs from Lichess's, file deleted; try again")
    else:
        log.info("sha256 matches Lichess's")


# Download a raw month: from Lichess, or from our copy on our server (source="server", needs the keys in .env)
def download(month: str, source: str = "lichess") -> Path:
    name = month_key(month)
    dst = local_dir(month) / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if source == "lichess":
        if dst.is_file():
            log.info("%s is already there", dst)
            return dst
        log.info("downloading %s from Lichess to %s", name, dst.parent)
        t0 = time.time()
        download_from_lichess(name, dst)
        log.info("done in %.1f minutes, checking the sha256", (time.time() - t0) / 60)
        check_sha256(name, dst)
        return dst
    s3, bucket = client()
    size = s3.head_object(Bucket=bucket, Key=name)["ContentLength"]
    if dst.is_file() and dst.stat().st_size == size:
        log.info("%s is already there", dst)
        return dst
    log.info("downloading %s (%.1f GB) to %s", name, size / 1e9, dst.parent)
    t0 = time.time()
    # a stopped download leaves no half file
    s3.download_file(bucket, name, str(dst), Config=DOWNLOAD)
    log.info("done in %.1f minutes, checking the sha256", (time.time() - t0) / 60)
    check_sha256(name, dst)
    return dst


# A raw month (a file on this computer, else downloaded from Lichess first); frames() gives its pieces in order
class MonthFile:

    def __init__(self, month: str):
        local = local_file(month)
        if local is None:
            local = download(month)
        self.raw = io.FileIO(local, "rb")
        self.key = local.name
        self.size = local.stat().st_size
        self.location = str(local)
        self.sha256 = None

    def frames(self, limit: int | None = None) -> Iterator[bytes]:
        """The compressed frames of the file in order (only the first `limit` if given).

        Lichess compresses a month as thousands of independent zstd frames of a few MB each, so every frame can be
        decompressed on its own and the cleanup can share them out to several processes. We read the file in
        chunks and cut off one whole frame at a time; zstd itself tells how long a frame is."""
        f = io.BufferedReader(self.raw, BUFFER)
        sha = hashlib.sha256()
        # data: read, but not given out yet; pos: where `data` starts in the file
        data = bytearray()
        pos = 0
        count = 0
        while limit is None or count < limit:
            size = frame_size(data, pos)
            while size is None:
                chunk = f.read(BUFFER)
                if not chunk:
                    if data:
                        raise ValueError(f"{self.key} ends inside a frame at byte {pos:,}: incomplete file")
                    if pos != self.size:
                        raise ValueError(f"{self.key}: read {pos:,} of {self.size:,} bytes")
                    self.sha256 = sha.hexdigest()
                    return
                sha.update(chunk)
                data += chunk
                size = frame_size(data, pos)
            frame = bytes(data[:size])
            del data[:size]
            pos += size
            if not is_skippable(frame):
                count += 1
                yield frame


def is_skippable(data) -> bool:
    """A frame without content (zstd allows such frames for metadata); Lichess's files have none."""
    return int.from_bytes(data[:4], "little") & 0xFFFFFFF0 == SKIPPABLE_MAGIC


def frame_size(data, pos: int) -> int | None:
    """The length of the frame at the start of `data`, or None if `data` does not hold the whole frame yet."""
    if len(data) < 8:
        return None
    if is_skippable(data):
        size = 8 + int.from_bytes(data[4:8], "little")
        return size if len(data) >= size else None
    if int.from_bytes(data[:4], "little") != ZSTD_MAGIC:
        raise ValueError(f"no zstd frame at byte {pos:,}")
    try:
        return zstd.get_frame_size(data)
    except zstd.ZstdError:
        if len(data) > MAX_FRAME:
            raise ValueError(f"no complete zstd frame in {MAX_FRAME:,} bytes from byte {pos:,}: damaged file")
        return None
