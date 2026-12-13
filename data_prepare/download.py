#!/usr/bin/env python3
"""Download exactly the videos listed in manifest.csv from the official MemInStream
Hugging Face repo, without needing any other code.

Deps:  pip install "huggingface_hub>=0.34" "fsspec[http]" aiohttp

Usage: python download.py [--out videos] [--workers 6]
Only the listed videos are pulled (HTTP range reads inside the published ZIPs).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import threading
from pathlib import Path
from zipfile import ZipFile

REPO = "zizi32/MemInStream"
ARCHIVES = tuple(f"videos_{i:03d}.zip" for i in range(1, 11))


def read_manifest(path: Path) -> dict[str, tuple[int, str]]:
    with path.open(newline="") as f:
        return {r["video"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.csv"))
    ap.add_argument("--out", type=Path, default=Path("videos"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    wanted = read_manifest(a.manifest)
    a.out.mkdir(parents=True, exist_ok=True)

    todo = {n for n, (size, _) in wanted.items()
            if not (a.out / n).is_file() or (a.out / n).stat().st_size != size}
    print(f"{len(wanted)} videos in manifest, {len(todo)} to download", flush=True)
    if not todo:
        return verify(a.out, wanted)

    from aiohttp import ClientTimeout
    from fsspec.implementations.http import HTTPFileSystem
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    lock = threading.Lock()
    remaining = set(todo)
    done = 0

    def grab(name: str) -> None:
        nonlocal done
        from aiohttp import ClientTimeout
        from fsspec.implementations.http import HTTPFileSystem
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        fs = HTTPFileSystem(headers={"Accept-Encoding": "identity"},
                            client_kwargs={"timeout": ClientTimeout(total=300), "trust_env": True},
                            cache_type="readahead")
        try:
            url = hf_hub_url(REPO, name, repo_type="dataset")
            meta = get_hf_file_metadata(url)
            if meta.commit_hash:
                url = hf_hub_url(REPO, name, repo_type="dataset", revision=meta.commit_hash)
            with fs.open(url, "rb", size=meta.size, block_size=8 << 20) as stream, ZipFile(stream) as z:
                members = {i.filename.removeprefix("./"): i for i in z.infolist()}
                for video in sorted(remaining):
                    member = members.get(f"videos/{video}")
                    if member is None:
                        continue
                    with lock:
                        if video not in remaining:
                            continue
                        remaining.discard(video)      # claim before writing
                    scratch = a.out / f".{video}.part"
                    try:
                        with z.open(member) as src, scratch.open("wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
                        scratch.replace(a.out / video)
                    except Exception as exc:            # give the claim back
                        with lock:
                            remaining.add(video)
                        print(f"  FAIL {video[:40]}: {exc}", file=sys.stderr, flush=True)
                        continue
                    with lock:
                        done += 1
                        print(f"  [{done}/{len(todo)}] {video[:48]}", flush=True)
        finally:
            for attr in ("close", "session"):
                obj = getattr(fs, attr, None)
                if attr == "close" and callable(obj):
                    obj()
                elif attr == "session" and obj is not None and hasattr(obj, "close"):
                    obj.close()

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(grab, ARCHIVES))

    if remaining:
        print(f"NOT FOUND in any archive: {len(remaining)}", file=sys.stderr)
    return verify(a.out, wanted)


def verify(root: Path, wanted: dict[str, tuple[int, str]]) -> int:
    bad = missing = ok = 0
    for name, (size, digest) in wanted.items():
        p = root / name
        if not p.is_file():
            missing += 1
            continue
        if p.stat().st_size != size or sha256(p) != digest:
            bad += 1
            print("MISMATCH", name, file=sys.stderr)
        else:
            ok += 1
    print(f"verified: ok {ok}, mismatch {bad}, missing {missing}")
    return 0 if bad == 0 and missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
