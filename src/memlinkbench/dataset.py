"""Prepare the MemInStream videos and annotations used by this project."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager, nullcontext
import json
from pathlib import Path, PurePosixPath
import shutil
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile, ZipInfo


DATASET_REPO = "zizi32/MemInStream"
ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/HKUST-LongGroup/MemInStream/"
    "main/MemInStream/annotations.json"
)
DEFAULT_DATASET_DIR = Path("data/MemInStream")
CATEGORY_OPTIONS = {
    "state-tracking": "State Tracking & Updating",
    "multi-evidence": "Multi-Evidence Integration",
}
TARGET_CATEGORIES = tuple(CATEGORY_OPTIONS.values())
ARCHIVE_NAMES = tuple(f"videos_{index:03d}.zip" for index in range(1, 11))
_MIB = 1024 * 1024
_ZIP_TAIL_BYTES = 128 * 1024


def read_annotations(path: Path | None = None) -> list[dict]:
    if path is None:
        with urlopen(ANNOTATIONS_URL, timeout=60) as response:
            rows = json.load(response)
    else:
        with path.expanduser().open(encoding="utf-8-sig") as stream:
            rows = json.load(stream)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("MemInStream annotations must be a JSON array of objects.")
    return rows


def select_questions(
    rows: list[dict], limit: int | None = None, *, categories: Sequence[str] = TARGET_CATEGORIES
) -> list[dict]:
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be positive.")
    if not categories or any(category not in TARGET_CATEGORIES for category in categories):
        raise ValueError("Select one or both supported MemInStream categories.")
    selected = [row for row in rows if row.get("level1") in categories][:limit]
    if not selected:
        raise ValueError("No annotations matched the selected MemInStream categories.")
    return selected


def video_member(value: str) -> str:
    """Convert an official video_path to its flat ZIP member name."""
    if not isinstance(value, str) or any(char in value for char in ("\x00", ":")):
        raise ValueError(f"Invalid video_path: {value!r}")
    path = PurePosixPath(value.replace("\\", "/"))
    if len(path.parts) != 2 or path.parts[0] != "videos" or path.suffix.lower() != ".mp4":
        raise ValueError(f"Invalid video_path: {value!r}")
    return path.as_posix()


@contextmanager
def staging_directory(parent: Path, prefix: str):
    parent = parent.resolve(strict=True)
    directory = parent / f"{prefix}{uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        if directory.resolve() != directory:
            raise RuntimeError(f"Temporary directory changed location: {directory}")
        shutil.rmtree(directory)


@contextmanager
def open_archive(name: str, archives_dir: Path | None, filesystem, staging: Path):
    if archives_dir is not None:
        with ZipFile(archives_dir / name) as archive:
            yield archive
    elif filesystem is not None:
        from aiohttp import ClientError
        from huggingface_hub import get_hf_file_metadata, hf_hub_url
        from huggingface_hub.constants import HF_HUB_ETAG_TIMEOUT

        url = hf_hub_url(DATASET_REPO, name, repo_type="dataset")
        host = urlsplit(url).hostname
        print(f"  Requesting ZIP metadata from {host}", flush=True)
        try:
            metadata = get_hf_file_metadata(url, timeout=HF_HUB_ETAG_TIMEOUT)
        except OSError as exc:
            raise OSError(f"HEAD metadata request to {host} failed: {exc}") from exc
        if metadata.size is None or metadata.size <= 0:
            raise OSError(f"Hugging Face did not report the size of {name}.")
        if metadata.commit_hash:
            url = hf_hub_url(DATASET_REPO, name, repo_type="dataset", revision=metadata.commit_hash)

        try:
            print("  Reading ZIP directory via HTTP Range", flush=True)
            with filesystem.open(url, "rb", size=metadata.size, block_size=8 * _MIB) as stream:
                # Cache the directory and ZIP64 trailer in one range read.
                tail_size = min(_ZIP_TAIL_BYTES, metadata.size)
                stream.seek(metadata.size - tail_size)
                if len(stream.read(tail_size)) != tail_size:
                    raise OSError(f"Incomplete ZIP directory read for {name}.")
                with ZipFile(stream) as archive:
                    yield archive
        except ClientError as exc:
            status = getattr(exc, "status", None)
            detail = f"HTTP {status}" if status else type(exc).__name__
            raise OSError(f"Archive request failed ({detail}).") from exc
    else:
        from huggingface_hub import hf_hub_download

        with staging_directory(staging, "archive-") as directory:
            path = hf_hub_download(DATASET_REPO, name, repo_type="dataset", local_dir=directory)
            with ZipFile(path) as archive:
                yield archive


def pending_videos(output: Path, selected: list[dict], selected_members: set[str]) -> set[str]:
    unexpected = {entry.name for entry in output.iterdir()} - {"annotations.json", "videos"}
    if unexpected:
        raise ValueError(f"Use a dedicated output directory. Unexpected entries in {output}: {sorted(unexpected)}")

    annotations = output / "annotations.json"
    if annotations.is_symlink() or (annotations.exists() and read_annotations(annotations) != selected):
        raise ValueError(f"{annotations} belongs to a different subset. Choose another --output-dir.")

    videos_dir = output / "videos"
    videos_dir.mkdir(exist_ok=True)
    if videos_dir.is_symlink() or videos_dir.resolve() != videos_dir:
        raise ValueError(f"The video directory points outside its expected path: {videos_dir}")

    complete = set()
    for entry in videos_dir.iterdir():
        member = f"videos/{entry.name}"
        if member not in selected_members or entry.is_symlink() or not entry.is_file():
            raise ValueError(f"Unexpected entry in the subset output: {entry}")
        if entry.stat().st_size > 0:
            complete.add(member)
    return selected_members - complete


def _archive_source(archives_dir: Path | None, download_archives: bool):
    filesystem = None
    archive_names = ARCHIVE_NAMES
    if archives_dir is not None:
        archive_names = tuple(path.name for path in sorted(archives_dir.glob("*.zip")))
    elif not download_archives:
        from aiohttp import ClientTimeout
        from fsspec.implementations.http import HTTPFileSystem
        from huggingface_hub.utils import build_hf_headers

        filesystem = HTTPFileSystem(
            headers={**build_hf_headers(), "Accept-Encoding": "identity"},
            client_kwargs={"timeout": ClientTimeout(total=120), "trust_env": True},
            cache_type="readahead",
        )
    return archive_names, filesystem


def _matching_members(archive: ZipFile, wanted: set[str]) -> dict[str, ZipInfo]:
    members = {}
    for item in archive.infolist():
        key = item.filename.removeprefix("./")
        if key in wanted:
            members.setdefault(key, item)
    return members


def _size_limited_questions(
    candidates: list[dict], limit: int | None, max_video_mib: int,
    archives_dir: Path | None, staging: Path, opened: ExitStack,
) -> tuple[list[dict], dict[str, ZipFile]]:
    names, filesystem = _archive_source(archives_dir, download_archives=False)
    paths = [video_member(row.get("video_path")) for row in candidates]
    unknown = set(paths)
    members: dict[str, ZipInfo] = {}
    archives: dict[str, ZipFile] = {}
    for name in names:
        print(f"Indexing {name} for video sizes", flush=True)
        try:
            archive = opened.enter_context(open_archive(name, archives_dir, filesystem, staging))
        except (OSError, BadZipFile, ValueError) as exc:
            raise OSError(f"Could not read the directory of {name}. {exc}") from exc
        archives[name] = archive
        matches = _matching_members(archive, unknown)
        members.update(matches)
        unknown.difference_update(matches)
        if not unknown:
            break
    small_enough = {key for key, item in members.items() if 0 < item.file_size <= max_video_mib * _MIB}
    selected = [row for row, path in zip(candidates, paths) if path in small_enough][:limit]
    if not selected:
        raise ValueError(f"No questions had an available video of at most {max_video_mib} MiB.")
    selected_paths = {video_member(row.get("video_path")) for row in selected}
    payload_bytes = sum(members[key].compress_size for key in selected_paths)
    print(f"Selected {len(selected)} questions and {len(selected_paths)} videos up to {max_video_mib} MiB each "
          f"({payload_bytes / _MIB:,.1f} MiB compressed ZIP payload)", flush=True)
    return selected, archives


def _extract_video(archive: ZipFile, item: ZipInfo, scratch: Path, destination: Path) -> None:
    started = last_report = monotonic()
    written = 0
    with archive.open(item) as source, scratch.open("wb") as target:
        while chunk := source.read(_MIB):
            target.write(chunk)
            written += len(chunk)
            now = monotonic()
            if now - last_report >= 5:
                print(f"    {written / _MIB:,.1f}/{item.file_size / _MIB:,.1f} MiB after "
                      f"{now - started:.0f}s", flush=True)
                last_report = now
    if written != item.file_size:
        raise OSError(f"Incomplete video {item.filename}, received {written} of {item.file_size} bytes.")
    scratch.replace(destination)
    print(f"    Saved {written / _MIB:,.1f} MiB in {monotonic() - started:.1f}s", flush=True)


def extract_videos(
    missing: set[str], output: Path, staging: Path, archives_dir: Path | None, download_archives: bool,
    *, indexed_archives: dict[str, ZipFile] | None = None,
) -> None:
    if indexed_archives is None:
        archive_names, filesystem = _archive_source(archives_dir, download_archives)
    else:
        archive_names, filesystem = tuple(indexed_archives), None
    scratch = staging / "video.part"
    for name in archive_names:
        handle = (open_archive(name, archives_dir, filesystem, staging) if indexed_archives is None
                  else nullcontext(indexed_archives[name]))
        try:
            if indexed_archives is None:
                print(f"Checking {name} ({len(missing)} videos still needed)", flush=True)
            with handle as archive:
                members = sorted(_matching_members(archive, missing).items(), key=lambda entry: entry[1].header_offset)
                if not members:
                    continue
                compressed_bytes = sum(item.compress_size for _, item in members)
                print(f"{name}: {len(members)} selected videos, {compressed_bytes / _MIB:,.1f} MiB compressed",
                      flush=True)
                for number, (key, member) in enumerate(members, start=1):
                    if member.file_size == 0:
                        raise ValueError(f"Empty video in {name}: {key}")
                    print(f"  [{number}/{len(members)}] {key} ({member.file_size / _MIB:,.1f} MiB)", flush=True)
                    _extract_video(archive, member, scratch, output / key)
                    missing.remove(key)
        except (OSError, BadZipFile, ValueError, EOFError) as exc:
            raise OSError(f"Could not read or extract {name}. {exc}") from exc
        if not missing:
            return

    examples = ", ".join(sorted(missing)[:5])
    raise FileNotFoundError(f"{len(missing)} selected video(s) were not found in the available ZIPs: {examples}")


def prepare_subset(
    output_dir: Path,
    *,
    annotations_path: Path | None = None,
    archives_dir: Path | None = None,
    categories: Sequence[str] = TARGET_CATEGORIES,
    limit: int | None = None,
    max_video_mib: int | None = None,
    download_archives: bool = False,
) -> dict[str, int]:
    """Select QA before downloading video bytes and publish the QA after extraction."""
    from filelock import FileLock, Timeout

    if limit is not None and limit <= 0:
        raise ValueError("--limit must be positive.")
    if max_video_mib is not None:
        if max_video_mib <= 0:
            raise ValueError("--max-video-mib must be positive.")
        if download_archives:
            raise ValueError("--max-video-mib requires ZIP directory access via HTTP Range or --archives-dir.")
    selected = select_questions(
        read_annotations(annotations_path), limit if max_video_mib is None else None, categories=categories,
    )
    output = output_dir.expanduser().resolve()
    if archives_dir is not None:
        archives_dir = archives_dir.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output.with_name(f".{output.name}.prepare.lock"), timeout=0):
            with staging_directory(output.parent, ".meminstream-") as staging, ExitStack() as opened:
                indexed_archives = None
                if max_video_mib is not None:
                    selected, indexed_archives = _size_limited_questions(
                        selected, limit, max_video_mib, archives_dir, staging, opened,
                    )
                selected_members = {video_member(row.get("video_path")) for row in selected}
                output.mkdir(exist_ok=True)
                missing = pending_videos(output, selected, selected_members)
                if missing:
                    extract_videos(missing, output, staging, archives_dir, download_archives,
                                   indexed_archives=indexed_archives)
                annotations = staging / "annotations.json"
                with annotations.open("w", encoding="utf-8") as stream:
                    json.dump(selected, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
                annotations.replace(output / "annotations.json")
    except Timeout as exc:
        raise RuntimeError(f"Another preparation process is using {output}.") from exc
    return {"questions": len(selected), "videos": len(selected_members)}
