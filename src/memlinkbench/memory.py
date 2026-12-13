"""Segment-by-segment video memories with an optional cross-segment update."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING

from .evaluation import Prediction

if TYPE_CHECKING:
    from .qwen import QwenBaseline
    from .video import SampledVideo


SEGMENT_SECONDS = 63
OVERLAP_SECONDS = 3
DEFAULT_MEMORY_TOKENS = 256

_WRITE_PROMPT = (
    "Write a concise, standalone memory in English for later questions about this video segment. "
    "Record the visible people, objects, actions, changing states, and relevant text in temporal order. "
    "Keep identifying details that distinguish similar entities and make uncertainty explicit. "
    "Return only the memory text."
)


@dataclass(frozen=True)
class SegmentMemory:
    start: float
    end: float
    content: str


def segment_windows(query_time: float) -> Iterator[tuple[float, float]]:
    """Yield 63-second windows until one reaches the query, with 3 seconds of overlap."""
    if not math.isfinite(query_time) or query_time < 0:
        raise ValueError("Query time must be finite and nonnegative.")
    start = 0.0
    while start < query_time:
        end = min(start + SEGMENT_SECONDS, query_time)
        yield start, end
        if end == query_time:
            break
        start += SEGMENT_SECONDS - OVERLAP_SECONDS


def tfidf_cosine(texts: Sequence[str], query_text: str) -> list[float]:
    """Score each text against the query using a shared TF-IDF vocabulary."""
    documents = [Counter(re.findall(r"[^\W\d_]+", text.casefold())) for text in [*texts, query_text]]
    frequency = Counter(word for document in documents for word in document)
    idf = {word: 1 + math.log((len(documents) + 1) / (count + 1)) for word, count in frequency.items()}
    vectors = [{word: count * idf[word] for word, count in document.items()} for document in documents]

    query = vectors[-1]
    query_norm = math.sqrt(sum(weight * weight for weight in query.values()))
    matches = []
    for vector in vectors[:-1]:
        norm = query_norm * math.sqrt(sum(weight * weight for weight in vector.values()))
        dot_product = sum(weight * query.get(word, 0.0) for word, weight in vector.items())
        matches.append(dot_product / norm if norm else 0.0)
    return matches


def most_related(memories: list[SegmentMemory], current: SegmentMemory) -> tuple[int, float]:
    """Compare all current memory texts by TF-IDF cosine, breaking ties by recency."""
    scores = tfidf_cosine([memory.content for memory in memories], current.content)
    return max(enumerate(scores), key=lambda item: (item[1], item[0]))


def parse_revision(text: str) -> tuple[str, str]:
    start, end = text.find("{"), text.rfind("}")
    try:
        result = json.loads(text[start:end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError as exc:
        raise ValueError("Memory revision did not return a valid JSON object.") from exc
    if not isinstance(result, dict) or set(result) != {"earlier", "current"}:
        raise ValueError("Memory revision must return both 'earlier' and 'current'.")
    earlier, current = result["earlier"], result["current"]
    if not all(isinstance(value, str) and value.strip() for value in (earlier, current)):
        raise ValueError("The two revised memories must be nonempty strings.")
    return earlier.strip(), current.strip()


class MemoryBaseline:
    """Build per-question memories, then answer with those memories as text."""

    def __init__(
        self, backend: QwenBaseline, *, linked: bool, memory_max_new_tokens: int = DEFAULT_MEMORY_TOKENS
    ) -> None:
        if memory_max_new_tokens <= 0:
            raise ValueError("--memory-max-new-tokens must be positive.")
        self._backend = backend
        self._linked = linked
        self._memory_tokens = memory_max_new_tokens

    def _revise(
        self, earlier: SegmentMemory, current: SegmentMemory, earlier_clip: SampledVideo, current_clip: SampledVideo
    ) -> tuple[str, str]:
        drafts = json.dumps({"earlier": asdict(earlier), "current": asdict(current)}, ensure_ascii=False)
        prompt = (
            "Use both labeled video segments and the draft memories below to revise both memories in English. "
            "Connect repeated entities, actions, or states where the videos support a correspondence. "
            "Keep the observable facts of each segment attached to its own time range, and preserve uncertainty "
            "when a connection is ambiguous. Keep each revision concise. "
            'Return a JSON object with only two string fields, "earlier" and "current".\n\n'
            f"Draft memories (times are in seconds):\n{drafts}"
        )
        clips = (("Earlier segment", earlier_clip), ("Current segment", current_clip))
        budget = 2 * self._memory_tokens + 64
        revision = self._backend.generate(prompt, clips=clips, max_new_tokens=budget)
        try:
            return parse_revision(revision)
        except ValueError:
            prompt += '\n\nOutput only valid JSON in this shape: {"earlier": "...", "current": "..."}.'
            return parse_revision(self._backend.generate(prompt, clips=clips, max_new_tokens=budget))

    def __call__(self, video: Path, query_time: float, question: str) -> Prediction:
        memories: list[SegmentMemory] = []
        links = []
        for start, end in segment_windows(query_time):
            clip = self._backend.sample_clip(video, start, end)
            if memories and clip.end <= memories[-1].end:
                break
            description = self._backend.generate(
                _WRITE_PROMPT, clips=(("Current segment", clip),), max_new_tokens=self._memory_tokens
            ).strip()
            if not description:
                raise ValueError(f"Empty memory for segment [{clip.start:g}, {clip.end:g}).")
            current = SegmentMemory(clip.start, clip.end, description)

            if self._linked and memories:
                index, similarity = most_related(memories, current)
                earlier = memories[index]
                earlier_clip = self._backend.sample_clip(video, earlier.start, earlier.end)
                earlier_text, current_text = self._revise(earlier, current, earlier_clip, clip)
                memories[index] = replace(earlier, content=earlier_text)
                current = replace(current, content=current_text)
                links.append({"previous_index": index, "current_index": len(memories), "similarity": similarity})

            memories.append(current)
            if clip.end < end:
                break   # The source video ended before the planned window.

        records = [asdict(memory) for memory in memories]
        prompt = (
            "Answer the question using the following text memories as your evidence. "
            "The memories are in video time order and their timestamps are in seconds.\n\n"
            f"{json.dumps(records, ensure_ascii=False)}\n\n{question}"
        )
        answer = self._backend.generate(prompt)
        return Prediction(answer, {"memories": records, "links": links})
