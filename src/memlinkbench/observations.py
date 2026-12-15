"""Ground observations in video windows and parse their text on the local GPU."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING

from .video import SampledVideo

if TYPE_CHECKING:
    from .qwen import QwenBaseline


OBSERVATION_WINDOW_SECONDS = 30
OBSERVATION_TEXT_TOKENS = 256
_MAX_OBSERVATIONS = 10
_PARSER_MAX_NEW_TOKENS = 1536
_KINDS = ("person", "object", "action", "text")

_VISUAL_PROMPT = (
    "Record the concrete visible facts in this short clip for later video questions. "
    "Use short sentences in English. Describe distinct people and objects with identifying details, "
    "actions and state changes in order, and legible names, markings, or other on-screen text. "
    "Describe what you can see and preserve uncertainty about unclear details."
)

_PARSER_PROMPT = (
    "Extract up to ten specific observations from the supplied video descriptions. "
    "Return a JSON object with an observations array. Include a record when a description contains visible facts. "
    "Each dictionary key identifies the evidence window for that description. "
    "Use the corresponding key in each record's window field. Use person, object, action, or text for kind. "
    "Copy a short, contiguous passage that states the fact verbatim into description. "
    "Copy any visible name or identifying number from that same passage into labels, or use an empty list. "
    "Prioritize distinctive entities, changes, actions, and readable text. "
    "Use only the supplied descriptions as evidence. Exclude generic commentary and uncertain guesses."
)

_PARSER_SCHEMA = {
    "type": "object",
    "required": ["observations"],
    "additionalProperties": False,
    "properties": {
        "observations": {
            "type": "array",
            "maxItems": _MAX_OBSERVATIONS,
            "items": {
                "type": "object",
                "required": ["window", "kind", "description", "labels"],
                "additionalProperties": False,
                "properties": {
                    "window": {"type": "string", "enum": ["w1", "w2", "w3", "w4"]},
                    "kind": {"type": "string", "enum": list(_KINDS)},
                    "description": {"type": "string"},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}


@dataclass(frozen=True)
class Observation:
    kind: str
    description: str
    labels: list[str]
    observed_at: list[float]


@dataclass(frozen=True)
class ObservationExtraction:
    observations: dict[str, Observation]
    windows: list[dict]
    parser_response: str | None = None
    error: str | None = None
    rejected: int = 0


class LocalObservationParser:
    """Reuse one local model for text-only extraction."""

    def __init__(self, model_path: Path, *, device: str = "auto", python: Path | None = None) -> None:
        path = model_path.expanduser()
        if path.name == "config.json":
            path = path.parent
        self.model_path = path = path.resolve()
        self._worker = None
        if path.is_dir():
            from .hf_observation_parser import TransformersObservationParser

            self._worker = TransformersObservationParser(path, device=device, python=python)
            self.backend = "transformers-bf16"
            return

        if not path.is_file():
            raise FileNotFoundError(f"Local observation parser model is unavailable: {path}")
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError(f"Pass a Qwen3.8-27B-FP8 directory or a GGUF file for the observation parser: {path}")
        try:
            from llama_cpp import Llama, LlamaGrammar, llama_supports_gpu_offload
        except ImportError as exc:
            raise ImportError("Install llama-cpp-python to run the local observation parser.") from exc

        use_gpu = device != "cpu"
        if use_gpu and not llama_supports_gpu_offload():
            raise RuntimeError("Install a CUDA-enabled llama-cpp-python build for the observation parser.")
        self._grammar = LlamaGrammar.from_json_schema(json.dumps(_PARSER_SCHEMA), verbose=False)
        self._model = Llama(
            model_path=str(path), n_ctx=4096, n_gpu_layers=-1 if use_gpu else 0, verbose=False,
        )
        self.backend = "llama.cpp"

    def __call__(self, sources: dict[str, str]) -> str:
        # Use Qwen3.8's non-thinking assistant prefix. Escape role delimiters in observed text.
        text = json.dumps(sources, ensure_ascii=False).replace("<", r"\u003c")
        prompt = (
            f"<|im_start|>system\n{_PARSER_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        if self._worker is not None:
            return self._worker(prompt)
        result = self._model.create_completion(
            prompt, grammar=self._grammar, max_tokens=_PARSER_MAX_NEW_TOKENS, temperature=0.0, stop=["<|im_end|>"],
        )
        return result["choices"][0]["text"].strip()

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
        else:
            self._model.close()


def _evidence_windows(clip: SampledVideo, previous_end: float) -> Iterator[SampledVideo]:
    """Slice sampled frames into short windows, keeping the overlap boundaries."""
    times = clip.timestamps or tuple(clip.start + index / clip.fps for index in clip.indices)
    cut = clip.start + OBSERVATION_WINDOW_SECONDS
    points = {clip.start, clip.end}
    while cut < clip.end:
        points.add(cut)
        cut += OBSERVATION_WINDOW_SECONDS
    if clip.start < previous_end < clip.end:
        points.add(previous_end)

    for start, end in pairwise(sorted(points)):
        first, last = bisect_left(times, start), bisect_left(times, end)
        if first == last:
            continue
        offset = math.floor((start - clip.start) * clip.fps)
        indices = [index - offset for index in clip.indices[first:last]]
        yield SampledVideo(
            frames=clip.frames[first:last], start=start, end=end, fps=clip.fps, indices=indices,
            total_slots=max(indices[-1] + 1, math.ceil((end - start) * clip.fps)),
            timestamps=times[first:last],
        )


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _decode_observations(response: str, windows: list[dict]) -> tuple[dict[str, Observation], int]:
    try:
        payload = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError("The observation parser returned incomplete or invalid JSON.") from exc
    rows = payload.get("observations") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("The observation parser must return an observations array.")

    sources = {item["window"]: (_normalized(item["text"]), item["observed_at"]) for item in windows}
    by_window: dict[str, list[Observation]] = {key: [] for key in sources}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        key, kind, description = row.get("window"), row.get("kind"), row.get("description")
        if not isinstance(key, str) or key not in sources or kind not in _KINDS or not isinstance(description, str):
            continue
        source_text, observed_at = sources[key]
        quote = _normalized(description)
        signature = (key, kind, quote)
        if not quote or quote not in source_text or signature in seen:
            continue
        labels = row.get("labels", [])
        grounded_labels = []
        for label in labels if isinstance(labels, list) else ():
            if isinstance(label, str) and label.strip():
                pattern = rf"(?<!\w){re.escape(_normalized(label))}(?!\w)"
                if re.search(pattern, quote) and label.strip() not in grounded_labels:
                    grounded_labels.append(label.strip())
        by_window[key].append(Observation(kind, description.strip(), grounded_labels, observed_at))
        seen.add(signature)

    ordered = [item for group in by_window.values() for item in group][:_MAX_OBSERVATIONS]
    observations = {f"o{index}": item for index, item in enumerate(ordered, start=1)}
    return observations, len(rows) - len(observations)


class ObservationExtractor:
    """Read the current segment in bounded windows and parse their replies together."""

    def __init__(
        self, backend: QwenBaseline, parse_text: Callable[[dict[str, str]], str],
        *, text_tokens: int = OBSERVATION_TEXT_TOKENS,
    ) -> None:
        self._backend = backend
        self._parse_text = parse_text
        self._text_tokens = text_tokens

    def __call__(self, clip: SampledVideo, previous_end: float) -> ObservationExtraction:
        windows = []
        for index, window in enumerate(_evidence_windows(clip, previous_end), start=1):
            text = self._backend.generate(
                _VISUAL_PROMPT, clips=(("Evidence window", window),), max_new_tokens=self._text_tokens,
                include_video_times=False,
            ).strip()
            windows.append({
                "window": f"w{index}", "start": window.start, "end": window.end,
                "observed_at": [window.timestamps[0], window.timestamps[-1]], "text": text,
            })

        sources = {item["window"]: item["text"] for item in windows if item["text"]}
        if not sources:
            return ObservationExtraction({}, windows, error="Qwen-VL returned empty observation text.")
        response = self._parse_text(sources)
        try:
            observations, rejected = _decode_observations(response, windows)
        except ValueError as exc:
            return ObservationExtraction({}, windows, parser_response=response, error=str(exc))
        error = None if observations else "The observation parser returned no grounded facts."
        return ObservationExtraction(observations, windows, response, error, rejected)
