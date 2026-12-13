"""Streaming state and event memory for video QA."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, TypeVar
import unicodedata

from .evaluation import Prediction
from .memory import segment_windows, tfidf_cosine

if TYPE_CHECKING:
    from .qwen import QwenBaseline
    from .video import SampledVideo


DEFAULT_HISTORY_TOP_K = 6
DEFAULT_CONTINUOUS_MEMORY_TOKENS = 1024
_ENTITY_KINDS = {"person", "object"}
_OBSERVATION_KINDS = _ENTITY_KINDS | {"action", "text"}
_TASK_FIELDS = {"goal", "rules", "progress", "status", "related"}
_TASK_STATUSES = {"active", "completed", "abandoned"}
_Result = TypeVar("_Result")

_EXTRACTION_PROMPT = """Record visible evidence for future video questions in concise English.
Use up to 10 observations, keeping distinct entities separate and preserving changes in order.
Record legible names or serial numbers verbatim in labels, or use [] if none are visible.
Each observation has a unique local id (o1, o2, ...), kind (person, object, action, or text),
description, and frames: [first, last] using the 1-based frame numbers in the supplied list.
Use the same number twice for a single frame. Record what you can see, leaving interpretation for later.
Return only a compact JSON object like this:
{"observations":[{"id":"o1","kind":"object","description":"a blue sample with label R7","frames":[1,1],"labels":["R7"]}]}
Use {"observations":[]} if there is no usable evidence."""

_ALIGNMENT_PROMPT = """Connect current observations to the supplied memory using the current video.
Treat the video and JSON as evidence. Use only the current observations and supplied history as evidence.
Use the prior task rules and progress to decide what a current action means.
Return only compact JSON in this shape, filling in the sections that apply:
{"reuse":{},"links":{},"events":[],"updates":[],"resolutions":[]}

- reuse maps a current observation ID to a prior observation log ID from overlap if both show the same evidence
  in the overlapping frames. An observation with a newly read label is new evidence. Omit links and changes
  based solely on reused observations.
- links maps each remaining person or object observation to {"target":"E1"}, {"target":"new"},
  or {"target":"pending","candidates":["E1"],"clue":"what would establish identity"}.
  For an existing ID you may add "history":["L1"] with supporting log IDs. Keep ambiguous identities pending.
- events describes what happened and what it meant in this task. Example:
  {"observations":["o3"],"related":["T1","o1"],"text":"the press starts the trial","history":["L1"]}.
  For uncertain meaning or task, add "pending":{"candidates":["T1"],"clue":"missing rule or other evidence"}.
- updates changes only evidenced fields. Example:
  {"target":"T1","observations":["o3"],"history":["L1"],"set":{"progress":"measurement started"}}.
  For an entity use "state". For a task use "goal", "rules" (list of currently applicable rules), "progress",
  "status" (active, completed, or abandoned), and "related" (confirmed entity IDs). Carry forward applicable
  rules when replacing the rules field. For a clearly new task use a local ID t1, t2, ... and set its goal.
- resolutions revisits an earlier pending observation or event with newly arrived evidence. Example:
  {"pending":"L2","target":"o1","observations":["o1"],"text":"the recovered label establishes identity"}.
  Supply a same-kind entity for an identity resolution, or a task and corrected interpretation for an event.

For related and target references use a known stable ID, a linked local entity observation, or a local task
created by updates. Cite at least one current observation for each event, update, or resolution. Use history
for supporting log IDs. Leave out guesses and fields without evidence."""


@dataclass(frozen=True)
class Observation:
    kind: str
    description: str
    labels: list[str]
    observed_at: list[float]


@dataclass
class StreamMemory:
    state_table: dict[str, dict] = field(default_factory=dict)
    log: dict[str, dict] = field(default_factory=dict)
    resolved: dict[str, str] = field(default_factory=dict)


def _dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _object(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object.")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")
    return value.strip()


def _strings(value: object, name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array of strings.")
    return list(dict.fromkeys(_text(item, name) for item in value))


def _records(value: object, name: str) -> list[dict]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array of objects.")
    return [_object(item, name) for item in value]


def _parse_response(text: str) -> dict:
    first, last = text.find("{"), text.rfind("}")
    try:
        return _object(json.loads(text[first:last + 1]), "response")
    except json.JSONDecodeError as exc:
        raise ValueError("Return one complete JSON object.") from exc


def _parse_observations(payload: dict, timestamps: tuple[float, ...]) -> dict[str, Observation]:
    observations = {}
    for row in _records(payload.get("observations"), "observations"):
        key = _text(row.get("id"), "observation.id")
        if not re.fullmatch(r"o[1-9][0-9]*", key) or key in observations:
            raise ValueError(f"Invalid or repeated observation ID {key!r}.")
        kind = _text(row.get("kind"), "observation.kind")
        if kind not in _OBSERVATION_KINDS:
            raise ValueError(f"Invalid observation kind {kind!r}.")
        frames = row.get("frames")
        if (not isinstance(frames, list) or len(frames) != 2
                or any(type(number) is not int for number in frames)
                or not 1 <= frames[0] <= frames[1] <= len(timestamps)):
            raise ValueError(f"{key} needs two ordered frame numbers between 1 and {len(timestamps)}.")
        observations[key] = Observation(
            kind, _text(row.get("description"), "observation.description"),
            _strings(row.get("labels", []), "observation.labels"),
            [timestamps[frames[0] - 1], timestamps[frames[1] - 1]],
        )
    return observations


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _labels(values: Iterable[str]) -> set[str]:
    return {_normalized(value) for value in values}


def _search_text(row: dict) -> str:
    return " ".join([
        row.get("fact", ""), row.get("interpretation", ""), *row.get("labels", []),
        row.get("pending", {}).get("clue", ""), _dump(list(row.get("changes", {}).values())),
    ])


def _retrieve(
    memory: StreamMemory, observations: dict[str, Observation], start: float, previous_end: float, top_k: int
) -> dict:
    rows = list(memory.log.values())
    labels = _labels(label for observation in observations.values() for label in observation.labels)
    exact = {key for key, state in memory.state_table.items() if labels & _labels(state["labels"])}
    query = " ".join(part for obs in observations.values() for part in [obs.description, *obs.labels])
    scores = tfidf_cosine([_search_text(row) for row in rows], query)
    matches = {
        row["id"]: (bool(labels & _labels(row.get("labels", [])) or exact.intersection(row["related_ids"])), score)
        for row, score in zip(rows, scores)
    }
    ranked = sorted(reversed(rows), key=lambda row: matches[row["id"]], reverse=True)
    overlap = [
        row["id"] for row in rows
        if start < previous_end and row["observed_at"][0] < previous_end and row["observed_at"][1] >= start
    ]
    selected = set(overlap)
    selected.update([
        row["id"] for row in ranked if row["id"] not in selected and any(matches[row["id"]])
    ][:top_k])
    selected.update(reference for key in tuple(selected) for reference in memory.log[key]["evidence"])

    state_ids = exact | {
        key for key, state in memory.state_table.items()
        if state["kind"] == "task" and state["fields"]["status"]["value"] == "active"
    }
    for key in tuple(state_ids):
        state_ids.update(memory.state_table[key]["fields"].get("related", {}).get("value", []))
    for key in selected:
        state_ids.update(memory.log[key]["related_ids"])
    pending = [
        row["id"] for row in ranked
        if "pending" in row and row["id"] not in memory.resolved
        and (row["id"] in selected or any(matches[row["id"]])
             or state_ids.intersection(row["pending"]["candidate_ids"] + row["related_ids"]))
    ]
    pending = list(dict.fromkeys([key for key in overlap if key in pending] + pending[:top_k]))
    selected.update(pending)
    selected.update(memory.resolved[key] for key in tuple(selected) if key in memory.resolved)
    for key in selected:
        row = memory.log[key]
        state_ids.update(row["related_ids"])
        state_ids.update(row.get("pending", {}).get("candidate_ids", []))
    for key in tuple(state_ids):
        state_ids.update(memory.state_table[key]["fields"].get("related", {}).get("value", []))

    states = {key: state for key, state in memory.state_table.items() if key in state_ids}
    for state in states.values():
        selected.update(state["labels"].values())
        selected.update(state["clues"].values())
        selected.update(value["evidence"] for value in state["fields"].values())
    selected.update(reference for key in tuple(selected) for reference in memory.log[key]["evidence"])
    return {
        "state_table": states, "event_log": [row for row in rows if row["id"] in selected],
        "overlap": overlap, "pending": pending,
    }


def _observation_key(kind: str, description: str, labels: list[str], span: list[float]) -> tuple:
    return kind, _normalized(description), frozenset(_labels(labels)), tuple(span)


class _MemoryWrite:
    """Validate a proposed segment write against a private copy before publishing it."""

    def __init__(
        self, memory: StreamMemory, context: dict, observations: dict[str, Observation],
        previous_end: float, written_at: float,
    ) -> None:
        self.draft = StreamMemory(memory.state_table.copy(), memory.log.copy(), memory.resolved.copy())
        self.states = self.draft.state_table
        self.shown_states = context["state_table"]
        self.shown_logs = {row["id"] for row in context["event_log"]}
        self.pending = set(context["pending"])
        self.overlap = {key: memory.log[key] for key in context["overlap"]
                        if memory.log[key]["kind"] == "observation"}
        self.observations = observations
        self.previous_end = previous_end
        self.written_at = written_at
        self.observation_logs: dict[str, str] = {}
        self.local_tasks: dict[str, str] = {}
        self.reused: dict[str, str] = {}
        self.next_ids = {
            prefix: 1 + sum(key.startswith(prefix) for key in self.states) for prefix in ("E", "T")
        }

    def _append(
        self, kind: str, span: list[float], related: list[str], evidence: list[str], **fields: object
    ) -> str:
        key = f"L{len(self.draft.log) + 1}"
        self.draft.log[key] = {
            "id": key, "kind": kind, "observed_at": span, "written_at": self.written_at,
            "related_ids": list(dict.fromkeys(related)), "evidence": list(dict.fromkeys(evidence)), **fields,
        }
        return key

    def _allocate(self, kind: str) -> str:
        prefix = "T" if kind == "task" else "E"
        key = f"{prefix}{self.next_ids[prefix]}"
        self.next_ids[prefix] += 1
        self.states[key] = {"kind": kind, "fields": {}, "labels": {}, "clues": {}}
        return key

    def _add_clue(self, entity: str, fact: str, labels: list[str], evidence: str) -> None:
        state = self.states[entity]
        clues = {key: value for key, value in state["clues"].items() if key != fact}
        clues[fact] = evidence
        self.states[entity] = {
            **state, "clues": dict(list(clues.items())[-4:]),
            "labels": {**state["labels"], **dict.fromkeys(labels, evidence)},
        }

    def _history(self, row: dict) -> list[str]:
        references = _strings(row.get("history", []), "history")
        for reference in references:
            if reference not in self.shown_logs:
                raise ValueError(f"History log {reference!r} was not supplied.")
        return references

    def _target(self, key: str) -> str | None:
        if key in self.shown_states:
            return key
        if key in self.local_tasks:
            return self.local_tasks[key]
        if key in self.observation_logs and self.observations[key].kind in _ENTITY_KINDS:
            log_id = self.observation_logs[key]
            resolved_id = self.draft.resolved.get(log_id, log_id)
            related = self.draft.log[resolved_id]["related_ids"]
            return related[0] if related else None
        raise ValueError(f"Unknown target {key!r}.")

    def _related(self, value: object, *, entities_only: bool = False) -> list[str]:
        targets = [self._target(key) for key in _strings(value, "related")]
        if entities_only and any(target is None or self.states[target]["kind"] not in _ENTITY_KINDS
                                 for target in targets):
            raise ValueError("Task relationships require confirmed person or object IDs.")
        return list(dict.fromkeys(target for target in targets if target is not None))

    def _ambiguity(self, row: dict, kind: str) -> dict:
        candidates = _strings(row.get("candidates", []), "candidates")
        for key in candidates:
            if key not in self.shown_states or self.shown_states[key]["kind"] != kind:
                raise ValueError(f"Unknown or incompatible candidate {key!r}.")
        return {"candidate_ids": candidates, "clue": _text(row.get("clue"), "pending.clue")}

    def _overlap_reuses(self, proposed: dict) -> dict[str, str]:
        reuses = {}
        for key, value in proposed.items():
            reference = _text(value, "reuse reference")
            observation = self.observations.get(key)
            older = self.overlap.get(reference)
            if (observation is None or older is None or reference in reuses.values()
                    or observation.kind != older["observation_kind"]
                    or observation.observed_at[1] >= self.previous_end
                    or observation.observed_at[0] > older["observed_at"][1]
                    or observation.observed_at[1] < older["observed_at"][0]
                    or _labels(observation.labels) - _labels(older["labels"])):
                raise ValueError(f"Invalid overlap reuse {key!r} -> {reference!r}.")
            reuses[key] = reference

        earlier = {}
        for key, row in self.overlap.items():
            signature = _observation_key(row["observation_kind"], row["fact"], row["labels"], row["observed_at"])
            earlier.setdefault(signature, []).append(key)
        signatures = {
            key: _observation_key(obs.kind, obs.description, obs.labels, obs.observed_at)
            for key, obs in self.observations.items() if obs.observed_at[1] < self.previous_end
        }
        counts = Counter(signatures.values())
        for key, signature in signatures.items():
            matches = earlier.get(signature, [])
            if key not in reuses and counts[signature] == 1 and len(matches) == 1 and matches[0] not in reuses.values():
                reuses[key] = matches[0]
        return reuses

    def _write_observations(self, payload: dict) -> None:
        self.reused = self._overlap_reuses(_object(payload.get("reuse", {}), "reuse"))
        links = _object(payload.get("links", {}), "links")
        entity_observations = {key for key, obs in self.observations.items() if obs.kind in _ENTITY_KINDS}
        if links.keys() - entity_observations or entity_observations - links.keys() - self.reused.keys():
            raise ValueError("Provide a link for every person or object observation that was not reused.")
        for key, obs in self.observations.items():
            if key in self.reused:
                self.observation_logs[key] = self.reused[key]
                continue
            fields = {"observation_kind": obs.kind, "fact": obs.description, "labels": obs.labels}
            related, history = [], []
            if obs.kind in _ENTITY_KINDS:
                link = _object(links[key], f"links.{key}")
                target = _text(link.get("target"), f"links.{key}.target")
                history = self._history(link)
                if target == "pending":
                    fields["pending"] = self._ambiguity(link, obs.kind)
                else:
                    if target == "new":
                        target = self._allocate(obs.kind)
                    elif target not in self.shown_states or self.shown_states[target]["kind"] != obs.kind:
                        raise ValueError(f"Unknown or incompatible entity {target!r} for {key}.")
                    related.append(target)
            log_id = self._append("observation", obs.observed_at, related, history, **fields)
            self.observation_logs[key] = log_id
            if related:
                self._add_clue(related[0], obs.description, obs.labels, log_id)

    def _sources(self, row: dict) -> tuple[list[str], list[float]]:
        keys = _strings(row.get("observations"), "observations")
        if not keys:
            raise ValueError("Cite at least one current observation.")
        spans = []
        for key in keys:
            if key not in self.observations:
                raise ValueError(f"Unknown observation {key!r}.")
            spans.append(self.observations[key].observed_at)
        return keys, [min(span[0] for span in spans), max(span[1] for span in spans)]

    def _has_new_observation(self, keys: list[str]) -> bool:
        return any(key not in self.reused for key in keys)

    def _write_resolution(self, row: dict) -> None:
        pending = _text(row.get("pending"), "resolution.pending")
        if pending not in self.pending or pending in self.draft.resolved:
            raise ValueError(f"Log {pending!r} is not an open pending record in context.")
        keys, _ = self._sources(row)
        if not any(key not in self.reused and self.observations[key].observed_at[1] >= self.previous_end
                   for key in keys):
            raise ValueError("A resolution needs evidence from newly arrived frames.")
        previous = self.draft.log[pending]
        target = self._target(_text(row.get("target"), "resolution.target"))
        expected_kind = previous.get("observation_kind", "task")
        if target is None or self.states[target]["kind"] != expected_kind:
            raise ValueError(f"Resolution of {pending} needs a confirmed {expected_kind} target.")
        text = _text(row["text"], "resolution.text") if "text" in row or expected_kind == "task" else "Identity confirmed."
        evidence = [pending, *(self.observation_logs[key] for key in keys), *self._history(row)]
        revision = self._append("resolution", previous["observed_at"], [target], evidence,
                                interpretation=text, resolves=pending)
        self.draft.resolved[pending] = revision
        if expected_kind in _ENTITY_KINDS:
            self._add_clue(target, previous["fact"], previous["labels"], revision)

    def _write_event(self, row: dict) -> None:
        keys, span = self._sources(row)
        if not self._has_new_observation(keys):
            return
        related = self._related(row.get("related", []))
        for key in keys:
            if self.observations[key].kind in _ENTITY_KINDS and (entity := self._target(key)) is not None:
                related.append(entity)
        fields = {}
        if "pending" in row:
            fields["pending"] = self._ambiguity(_object(row["pending"], "event.pending"), "task")
        evidence = [*(self.observation_logs[key] for key in keys), *self._history(row)]
        self._append("event", span, related, evidence, interpretation=_text(row.get("text"), "event.text"), **fields)

    def _write_update(self, row: dict, keys: list[str], span: list[float]) -> None:
        key = _text(row.get("target"), "update.target")
        target = self._target(key)
        if target is None:
            raise ValueError(f"Cannot update unconfirmed entity {key!r}.")
        state = self.states[target]
        fields = state["fields"]
        changes = _object(row.get("set"), "update.set").copy()
        allowed = _TASK_FIELDS if state["kind"] == "task" else {"state"}
        if not changes or changes.keys() - allowed:
            raise ValueError(f"Updates to {target} may set only {', '.join(sorted(allowed))}.")
        if state["kind"] == "task" and not fields:
            if "goal" not in changes:
                raise ValueError(f"New task {key!r} needs a goal.")
            changes.setdefault("status", "active")
        for name, value in changes.items():
            if name == "rules":
                changes[name] = _strings(value, "rules")
            elif name == "related":
                changes[name] = self._related(value, entities_only=True)
            else:
                changes[name] = _text(value, name)
        if "status" in changes and changes["status"] not in _TASK_STATUSES:
            raise ValueError("Task status must be active, completed, or abandoned.")

        evidence = [*(self.observation_logs[key] for key in keys), *self._history(row)]
        log_id = self._append("update", span, [target, *changes.get("related", [])], evidence, changes=changes)
        current = {
            name: {"value": value, "at": span[1], "evidence": log_id}
            for name, value in changes.items() if name not in fields or span[1] >= fields[name]["at"]
        }
        self.states[target] = {**state, "fields": {**fields, **current}}

    def apply(self, payload: dict) -> tuple[StreamMemory, dict[str, str]]:
        self._write_observations(payload)
        updates = []
        for row in _records(payload.get("updates", []), "updates"):
            keys, span = self._sources(row)
            if not self._has_new_observation(keys):
                continue
            target = _text(row.get("target"), "update.target")
            if re.fullmatch(r"t[1-9][0-9]*", target) and target not in self.local_tasks:
                self.local_tasks[target] = self._allocate("task")
            updates.append((row, keys, span))
        for row in _records(payload.get("resolutions", []), "resolutions"):
            self._write_resolution(row)
        for row in _records(payload.get("events", []), "events"):
            self._write_event(row)
        for row, keys, span in updates:
            self._write_update(row, keys, span)
        return self.draft, self.reused


class ContinuousMemory:
    """Extract, retrieve, align, and write memory one segment at a time."""

    def __init__(
        self, backend: QwenBaseline, *, history_top_k: int = DEFAULT_HISTORY_TOP_K,
        memory_max_new_tokens: int = DEFAULT_CONTINUOUS_MEMORY_TOKENS,
    ) -> None:
        if history_top_k <= 0 or memory_max_new_tokens <= 0:
            raise ValueError("History size and memory token budget must be positive.")
        self._backend = backend
        self._top_k = history_top_k
        self._memory_tokens = memory_max_new_tokens

    def _generate_json(
        self, prompt: str, clip: SampledVideo, validate: Callable[[dict], _Result]
    ) -> tuple[_Result | None, str | None]:
        error = None
        for _ in range(2):
            request = prompt if error is None else f"{prompt}\n\nCorrect the previous response. {error}"
            response = self._backend.generate(
                request, clips=(("Current segment", clip),), max_new_tokens=self._memory_tokens,
            )
            try:
                return validate(_parse_response(response)), None
            except ValueError as exc:
                error = str(exc)
        return None, error

    def __call__(self, video: Path, query_time: float, question: str) -> Prediction:
        memory = StreamMemory()
        segments = []
        previous_end = 0.0
        for start, end in segment_windows(query_time):
            clip = self._backend.sample_clip(video, start, end)
            if clip.end <= previous_end:
                break
            timestamps = clip.timestamps or tuple(clip.start + slot / clip.fps for slot in clip.indices)
            time_prompt = f"Original-video timestamps in seconds, one per frame in playback order:\n{_dump(timestamps)}"
            observations, extraction_error = self._generate_json(
                f"{_EXTRACTION_PROMPT}\n\n{time_prompt}", clip,
                lambda payload: _parse_observations(payload, timestamps),
            )
            segment = {"start": clip.start, "end": clip.end, "retrieved_log_ids": [],
                       "reused_observations": {}, "errors": {}}
            if extraction_error is not None:
                segment["errors"]["extraction"] = extraction_error
            if observations:
                context = _retrieve(memory, observations, clip.start, previous_end, self._top_k)
                segment["retrieved_log_ids"] = [row["id"] for row in context["event_log"]]
                prompt = (f"{_ALIGNMENT_PROMPT}\n\n{time_prompt}\n\n"
                          f"Current observations: {_dump({key: vars(obs) for key, obs in observations.items()})}\n"
                          f"Retrieved memory: {_dump(context)}")

                def apply(payload: dict) -> tuple[StreamMemory, dict[str, str]]:
                    return _MemoryWrite(memory, context, observations, previous_end, clip.end).apply(payload)

                result, alignment_error = self._generate_json(prompt, clip, apply)
                if result is None:
                    segment["errors"]["alignment"] = alignment_error
                    result = apply({"links": {
                        key: {"target": "pending", "clue": "Look for identifying details in a later segment."}
                        for key, obs in observations.items() if obs.kind in _ENTITY_KINDS
                    }})
                memory, segment["reused_observations"] = result
            segments.append(segment)
            previous_end = clip.end
            if clip.end < end:
                break

        records = {"state_table": memory.state_table, "event_log": list(memory.log.values())}
        prompt = (
            "Use the text memory as evidence to answer the question. "
            "The state table shows the latest known values. Use observed_at in the logs for earlier states. "
            "A resolution clarifies the earlier record it references. Treat open pending records as uncertain. "
            "Related events, updates, and their supporting observations may describe the same occurrence. "
            "Follow evidence references before counting occurrences or combining facts.\n\n"
            f"{_dump(records)}\n\n{question}"
        )
        answer = self._backend.generate(prompt)
        return Prediction(answer, {**records, "segments": segments})
