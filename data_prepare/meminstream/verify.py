#!/usr/bin/env python3
"""Verify downloaded videos against manifest.csv (size + sha256)."""
import csv, hashlib, sys
from pathlib import Path

root = Path(__file__).resolve().parents[2] / 'data/MemInStream-630/videos'
bad = missing = ok = 0
with Path(__file__).with_name('manifest.csv').open(newline='', encoding='utf-8') as manifest:
    rows = list(csv.DictReader(manifest))
for row in rows:
    p = root/row['video']
    if not p.is_file():
        missing += 1
        continue
    if p.stat().st_size != int(row['bytes']):
        bad += 1
        print('SIZE MISMATCH', row['video'])
        continue
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    if h.hexdigest() != row['sha256']:
        bad += 1
        print('SHA MISMATCH', row['video'])
    else:
        ok += 1
print(f'ok {ok}, size/hash mismatch {bad}, missing {missing}')
sys.exit(0 if bad == 0 and missing == 0 else 1)
