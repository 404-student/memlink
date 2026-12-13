"""Download and prepare the two MemInStream task categories."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import BadZipFile

from src.memlinkbench.dataset import CATEGORY_OPTIONS, DEFAULT_DATASET_DIR, TARGET_CATEGORIES, prepare_subset


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--annotations", type=Path, help="Use a local copy of the official annotations JSON.")
    parser.add_argument("--category", action="append", choices=CATEGORY_OPTIONS,
                        help="Select a category. Repeat to include both. Defaults to both.")
    parser.add_argument("--limit", type=int, help="Use only the first N questions after category filtering.")
    parser.add_argument("--max-video-mib", type=int, help="Filter by video size in MiB before applying --limit.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archives-dir", type=Path, help="Read existing ZIP archives from this directory.")
    source.add_argument("--download-archives", action="store_true", help="Download one complete ZIP at a time for extraction.")
    args = parser.parse_args()

    try:
        counts = prepare_subset(
            args.output_dir,
            annotations_path=args.annotations,
            archives_dir=args.archives_dir,
            categories=tuple(CATEGORY_OPTIONS[key] for key in args.category) if args.category else TARGET_CATEGORIES,
            limit=args.limit,
            max_video_mib=args.max_video_mib,
            download_archives=args.download_archives,
        )
    except (OSError, ValueError, RuntimeError, BadZipFile, ImportError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(f"Prepared {counts['questions']} questions and {counts['videos']} videos in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
