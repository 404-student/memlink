"""Question-independent visual observations and optional disk reuse for continuous memory."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from .qwen import QwenBaseline
    from .video import SampledVideo


WINDOW_SECONDS = 30
DEFAULT_CONTINUOUS_MEMORY_TOKENS = 224
EXTRACTION_VERSION = "timed-events-v1"

_EXTRACT = """Watch the entire clip. Make a concise chronological record for someone who cannot see it.
Write short English sentences, one per meaningful change. Start each line with the approximate
clip-local second in brackets, like [0s]. Use only the sampled seconds listed below.
Keep the actor, action, item and destination together. Enclose the main item in {braces} when clear,
including its distinguishing features. Bind exact readable words, brands, colors, numbers and symbols to
their item. For screens, scores or instructions, preserve names, previous and new values, and corrections.
Distinguish a new item from another view of the same one. Mention ongoing activity once.
For repeated actions report one count with the visible occurrence times if clear, otherwise describe
the sequence without guessing a number. Never fill time by repeating lines or describing camera motion.
Check the whole clip including the end. Skip unchanged intervals. Stop when there is no new information.
No headings, tables or JSON."""


def _key(line: str) -> str:
    # Preserve clock prefixes and numbers. Repeated actions at different times are separate evidence.
    line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line)
    return " ".join(line.casefold().split()).strip(" .")


def _cycle_length(keys: list[str], start: int) -> tuple[int, int]:
    """Return (period, end) for a run of >=3 cycles covering >=6 rows, or (0, start)."""
    for period in range(1, 5):
        block = keys[start:start + period]
        end = start + period
        while end + period <= len(keys) and keys[end:end + period] == block:
            end += period
        if end - start >= max(6, 3 * period):
            return period, end
    return 0, start


def looping_suffix(text: str) -> bool:
    """Only end generation on a repeating suffix of completed lines."""
    lines = text.split("\n")[:-1]
    if len(lines) < 6:
        return False
    keys = [_key(line) for line in lines if line.strip()]
    for period in range(1, 5):
        length = max(6, 3 * period)
        if len(keys) >= length and keys[-length:] == keys[-period:] * (length // period):
            return True
    return False


def compact_cycles(lines: list[str], *, interrupted: bool = False) -> tuple[list[str], int]:
    """Keep one example of a suspected loop and preserve unrelated events after it."""
    keys = [_key(line) for line in lines]
    kept = []
    removed = 0
    i = 0
    while i < len(lines):
        period, end = _cycle_length(keys, i)
        if not period:
            kept.append(lines[i])
            i += 1
            continue
        kept.extend(lines[i:i + period])
        # A length cap can interrupt the final copy partway through the pattern.
        tail = end
        while tail < len(lines) and keys[i + (tail - i) % period] == keys[tail]:
            tail += 1
        if interrupted and tail == len(lines) - 1 and keys[i + (tail - i) % period].startswith(keys[tail]):
            tail += 1
        if tail == len(lines):
            end = tail
        removed += end - i - period
        i = end
    return kept, removed


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    seconds: list[int]
    response: str
    stopped_on_loop: bool
    hit_token_limit: bool = False


def extract_window(backend: QwenBaseline, clip: SampledVideo, tokens: int) -> Window:
    seconds = list(clip.indices)
    groups = [", ".join(map(str, group)) for _, group in groupby(seconds, key=lambda sec: sec // 5)]
    prompt = f"{_EXTRACT}\nSampled clip-local seconds in 5s groups: {' | '.join(groups)}."
    stopped = False

    def stop_when(text: str) -> bool:
        nonlocal stopped
        stopped = looping_suffix(text)
        return stopped

    stats = {}
    response = backend.generate(
        prompt, clips=(("Current clip", clip),), max_new_tokens=tokens,
        include_video_times=False, stop_when=stop_when, generation_stats=stats,
    )
    return Window(clip.start, clip.end, seconds, response, stopped, stats.get("generated_tokens") == tokens)


class WindowCache:
    """Cache only raw visual output, before parsing, linking or seeing the question."""

    def __init__(self, directory: Path, model: str, checkpoint: str) -> None:
        self.directory = directory.expanduser()
        self.configuration = (EXTRACTION_VERSION, _EXTRACT, model, checkpoint)

    def path_for(self, video: Path, start: float, end: float, tokens: int) -> Path:
        stat = video.stat()
        key = (self.configuration, str(video.resolve()), stat.st_size, stat.st_mtime_ns,
               float(start), float(end), tokens)
        digest = sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
        return self.directory / digest[:2] / f"{digest}.json"

    @staticmethod
    def read(path: Path, start: float, end: float) -> Window | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            window = Window(**data)
            if (window.start == start and start < window.end <= end
                    and isinstance(window.response, str) and window.response.strip()
                    and type(window.stopped_on_loop) is bool
                    and type(window.hit_token_limit) is bool
                    and isinstance(window.seconds, list) and window.seconds
                    and all(type(s) is int and 0 <= s < math.ceil(window.end - start) for s in window.seconds)):
                return window
        except (FileNotFoundError, ValueError, TypeError):
            pass
        return None

    @staticmethod
    def write(path: Path, window: Window) -> None:
        if not window.response.strip():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(asdict(window), ensure_ascii=False, allow_nan=False), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
