# MemInStream subset — 630 questions (Qwen3-VL-8B evaluation)

## What this is

A reproducible 1/3 subset of the two MemInStream categories used by the shipped
`MemLinkBench` code (`TARGET_CATEGORIES`):

- State Tracking & Updating (STU): 212 questions
- Multi-Evidence Integration (MEI): 418 questions
- Total: 630 questions, 623 unique videos, ~27 GiB of video

Selection rule: every 3rd question of the 1890-question two-category set, i.e. `rows[::3]`
in annotation order. This is a systematic sample; it reproduces the full-set category ratio
(66 : 34) and the full-set direct accuracy to within 0.2 points (16.83 % vs 16.61 %).

Not included: 2 questions that reference 35–38 GiB "merged" videos (excluded from the
1890-question set as well), and the other two MemInStream categories (Episodic Retrieval,
Contextual Memory).

## Files

| File | Content |
|---|---|
| `annotations.json` | 630 annotation rows, exact official fields |
| `index_map.json` | global question index → question text |
| `manifest.csv` | video name, byte size, sha256 for all 623 videos |
| `download.py` | **standalone downloader** (only pip deps, no other code needed) |
| `prepare.sh` | alternative: rebuild via the original MemLinkBench code |
| `verify.py` | check downloaded videos against `manifest.csv` |

## Rebuild the video directory

Run from the repository root. For the standalone downloader:

```bash
mkdir -p data/MemInStream-630
python -m pip install "huggingface-hub>=0.34,<1" "fsspec[http]>=2024.6.1" aiohttp
cp data_prepare/meminstream/annotations.json data/MemInStream-630/annotations.json
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python data_prepare/meminstream/download.py --out data/MemInStream-630/videos --workers 6
```

`download.py` reads `manifest.csv`, opens the ten published ZIPs over HTTP range reads,
extracts only the 623 listed videos and verifies size + sha256. Re-running resumes: files
already present with the right size are skipped.

Alternatively, install the repository requirements and run
`bash data_prepare/meminstream/prepare.sh`. Both methods write to `data/MemInStream-630/`.
To check the videos again, run `python data_prepare/meminstream/verify.py`.

Speed reference: one stream ~6.6 MB/s (~70 min), six parallel streams ~20 MB/s (~25 min).

Then evaluate with the shipped script:

```bash
python -m scripts.evaluate_meminstream \
  --model qwen3-vl-8b --model-path /path/to/Qwen3-VL-8B-Instruct \
  --dataset-dir data/MemInStream-630 --device cuda:0 --output-dir results/x
```

## Reference results (Qwen3-VL-8B-Instruct, greedy)

| Condition | N | Accuracy |
|---|---|---|
| direct, recent 30 frames @1fps | 630 | 16.83 % |
| segment-memory (63 s / 3 s overlap) | 630 | 26.19 % |
| random guess (5-way) | — | ~20 % |
| text-only, no video | 630 | 10.79 % |

By category (direct / segment-memory): STU 21.23 % / 33.02 %, MEI 14.59 % / 22.73 %.
