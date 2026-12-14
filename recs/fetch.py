"""Download MovieLens 1M. Raw data is not redistributed and is git-ignored.

Primary source: the official GroupLens zip, with normal TLS verification.
If that host's certificate cannot be verified (this happened on the author's
machine behind antivirus TLS inspection), the script falls back to a Hugging
Face mirror of the same two files and checks that the byte sizes match the
official files and that the row count is 1,000,209. TLS checks are never
switched off.
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

OFFICIAL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
MIRROR = "https://huggingface.co/datasets/nasserCha/movielens_rating_1m/resolve/main/{}"
# byte sizes of the official files, used to check the mirror
EXPECTED_SIZE = {"ratings.dat": 24594131, "movies.dat": 171308}
# SHA-256 of the two files the published results were produced from (same byte sizes as the official files)
EXPECTED_SHA256 = {
    "ratings.dat": "506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f",
    "movies.dat": "0140fc2356357c1a851d0f52e893a1e4d3696df632c4141cea8d5bc3d621f0b9",
}
EXPECTED_ROWS = 1_000_209
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
TARGET = RAW / "ml-1m"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=180) as r:
        return r.read()


def fetch(force: bool = False) -> Path:
    if (TARGET / "ratings.dat").exists() and (TARGET / "movies.dat").exists() and not force:
        return TARGET
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    TARGET.mkdir(parents=True, exist_ok=True)
    try:
        print(f"Downloading {OFFICIAL}", flush=True)
        with zipfile.ZipFile(io.BytesIO(_get(OFFICIAL))) as z:
            z.extractall(RAW)
        print("Source: official GroupLens zip")
    except Exception as e:  # certificate or network problem
        print(f"Official download failed ({type(e).__name__}); using Hugging Face mirror", flush=True)
        for name, size in EXPECTED_SIZE.items():
            data = _get(MIRROR.format(name))
            if len(data) != size:
                raise RuntimeError(f"{name}: got {len(data)} bytes, expected {size}")
            (TARGET / name).write_bytes(data)
        print("Source: Hugging Face mirror (sizes match official files)")
    for name, digest in EXPECTED_SHA256.items():
        got = hashlib.sha256((TARGET / name).read_bytes()).hexdigest()
        if got != digest:
            raise RuntimeError(f"{name}: SHA-256 {got} does not match the file the results were produced from")
    n = sum(1 for _ in open(TARGET / "ratings.dat", "rb"))
    if n != EXPECTED_ROWS:
        raise RuntimeError(f"ratings.dat has {n} rows, expected {EXPECTED_ROWS}")
    return TARGET


if __name__ == "__main__":
    import sys

    print(fetch(force="--force" in sys.argv))
