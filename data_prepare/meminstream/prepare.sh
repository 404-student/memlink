#!/usr/bin/env bash
# Rebuild data/MemInStream-630/videos from the official HF dataset using the shipped code.
set -e
cd "$(dirname "$0")/../.."
python -m scripts.prepare_meminstream \
  --annotations data_prepare/meminstream/annotations.json \
  --output-dir data/MemInStream-630
