"""Run and score a plain video QA baseline on the MemInStream subset."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from string import ascii_uppercase
import unicodedata
from typing import TextIO

from .dataset import read_annotations, select_questions, video_member


Answer = tuple[str, ...] | bool | int | None


@dataclass(frozen=True)
class Prediction:
    answer: str
    details: dict[str, object]
    memory: str | None = None
    debug: list[dict] | None = None


Predict = Callable[[Path, float, str], str | Prediction]


def parse_time(value: int | float | str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid query time: {value!r}")
    parts = str(value).strip().replace("：", ":").split(":")
    if len(parts) > 3:
        raise ValueError(f"Invalid query time: {value!r}")
    components = [float(part) for part in parts]
    if not all(math.isfinite(part) and part >= 0 for part in components):
        raise ValueError(f"Invalid query time: {value!r}")
    return sum(part * 60**index for index, part in enumerate(reversed(components)))


def clean_answer(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).strip().replace("**", "").replace("`", "")
    prefix = r"^(?:answer\s*:|the\s+answer\s+is\b|答案(?:是|为|:))\s*"
    return re.sub(prefix, "", text, flags=re.IGNORECASE).strip(" .。!！\n\r\t")


def choice_answer(value: object, options: tuple[str, ...]) -> tuple[str, ...] | None:
    if isinstance(value, list) and value:
        parsed = [choice_answer(part, options) for part in value]
        if any(part is None for part in parsed):
            return None
        return tuple(sorted({letter for part in parsed if part for letter in part}))
    if not isinstance(value, str) or not options:
        return None

    text = clean_answer(value)
    if text.startswith("["):
        try:
            array = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(array, list):
                return choice_answer(array, options)

    labels = ascii_uppercase[:len(options)]
    token = text.upper().strip("()[] ")
    if re.fullmatch(r"[A-Z](?:\s*[,、;/]\s*[A-Z])*", token):
        letters = set(re.findall(r"[A-Z]", token))
        return tuple(sorted(letters)) if letters <= set(labels) else None

    matches = []
    for label, option in zip(labels, options):
        forms = (option, f"{label}. {option}", f"{label}) {option}")
        if text.casefold() in {clean_answer(form).casefold() for form in forms}:
            matches.append(label)
    return tuple(matches) if len(matches) == 1 else None


def parse_answer(kind: str, value: object, options: tuple[str, ...]) -> Answer:
    if kind == "choice":
        return choice_answer(value, options)
    if kind == "binary":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            text = clean_answer(value).casefold()
            if text in {"yes", "true", "是", "对", "正确", "真"}:
                return True
            if text in {"no", "false", "否", "不", "不对", "错误", "错", "假"}:
                return False
    if kind == "counting":
        if type(value) is int and value >= 0:
            return value
        if isinstance(value, str):
            match = re.fullmatch(r"([0-9]+)(?:\s*(?:times?|次))?", clean_answer(value), re.IGNORECASE)
            if match:
                return int(match.group(1))
    return None


def question_kind(row: dict) -> str:
    question_type = str(row.get("question_type", "")).strip().lower()
    if question_type == "binary":
        return "binary"
    if row.get("options") or question_type in {"multiple-choice", "multiple-select"}:
        return "choice"
    original_task = str(row.get("original_task", "")).strip().lower()
    if question_type in {"counting", "count"} or original_task in {"repetition event count", "rec"}:
        return "counting"
    return "open"


def reference_answer(row: dict, kind: str, options: tuple[str, ...]) -> Answer:
    if kind == "choice":
        if row.get("correct_option") is not None:
            return choice_answer(row["correct_option"], options)
        indices = row.get("correct_index")
        if indices is not None:
            if not isinstance(indices, list):
                indices = [indices]
            if indices and all(type(index) is int and 0 <= index < len(options) for index in indices):
                return tuple(ascii_uppercase[index] for index in sorted(set(indices)))
            return None
    return parse_answer(kind, row.get("answer"), options)


def make_prompt(question: str, kind: str, options: tuple[str, ...]) -> str:
    lines = [f"Question: {question.strip()}"]
    if kind == "choice":
        lines.extend(f"{letter}. {option}" for letter, option in zip(ascii_uppercase, options))
        lines.append("Select every correct option supported by the video. Reply with only the letter(s), separated by commas.")
    elif kind == "binary":
        lines.append("Reply with only Yes or No.")
    elif kind == "counting":
        lines.append("Reply with only a nonnegative integer.")
    return "\n".join(lines)


@dataclass(frozen=True)
class Question:
    index: int
    source_id: str | int | None
    video: Path
    member: str
    time: float
    category: str
    task: str
    kind: str
    options: tuple[str, ...]
    reference: Answer
    prompt: str


def load_evaluation(dataset_dir: Path, limit: int | None = None) -> list[Question]:
    root = dataset_dir.expanduser().resolve()
    rows = select_questions(read_annotations(root / "annotations.json"), limit)
    items = []
    for index, row in enumerate(rows, start=1):
        member = video_member(row.get("video_path"))
        path = (root / member).resolve()
        if not path.is_relative_to(root / "videos") or not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Question {index} has an unavailable video: {root / member}")
        time = parse_time(row.get("query_time", row.get("Question time")))
        question = row.get("question", row.get("Question"))
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Question {index} has no question text.")
        raw_options = row.get("options") or []
        if not isinstance(raw_options, list) or len(raw_options) > len(ascii_uppercase):
            raise ValueError(f"Question {index} has invalid options.")
        options = tuple(re.sub(r"^[A-Z][.):]\s*", "", str(option)).strip() for option in raw_options)
        kind = question_kind(row)
        items.append(Question(
            index, row.get("source_id"), path, member, time, row["level1"],
            str(row.get("level2") or "Unspecified"), kind, options,
            reference_answer(row, kind, options), make_prompt(question, kind, options),
        ))
    return items


def summarize(counts: Counter) -> dict:
    excluded = counts["excluded"]
    scored = sum(counts.values()) - excluded
    return {
        "questions": scored + excluded,
        "scored": scored,
        "correct": counts["correct"],
        "wrong": scored - counts["correct"],
        "unparseable": counts["unparseable"],
        "invalid_reference": counts["invalid_reference"],
        "excluded": excluded,
        "accuracy": counts["correct"] / scored if scored else None,
    }


def _write_record(stream: TextIO, record: dict) -> None:
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()


def evaluate(questions: list[Question], predict: Predict, output_dir: Path, *, settings: dict) -> dict:
    """Write per-question predictions and publish accuracy only after a complete run."""
    output_dir.mkdir(parents=True, exist_ok=False)
    overall: Counter = Counter()
    by_category: dict[str, Counter] = defaultdict(Counter)
    by_task: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

    memory_totals = Counter()
    memory_count = 0
    with ExitStack() as files:
        stream = files.enter_context((output_dir / "predictions.jsonl").open("w", encoding="utf-8"))
        memory_stream = debug_stream = None
        for item in questions:
            raw = None
            predicted = None
            details = {}
            if item.kind == "open":
                status = "excluded"
            elif item.reference is None:
                status = "invalid_reference"
            else:
                try:
                    response = predict(item.video, item.time, item.prompt)
                except Exception as exc:
                    raise RuntimeError(f"Inference stopped at question {item.index} ({item.member}): {exc}") from exc
                if isinstance(response, Prediction):
                    raw = response.answer
                    details = response.details
                    # Sidecars use the question index, since excluded rows never invoke the model.
                    reference = {"index": item.index, "source_id": item.source_id}
                    if response.memory is not None:
                        if memory_stream is None:
                            memory_stream = files.enter_context(
                                (output_dir / "memories.jsonl").open("w", encoding="utf-8")
                            )
                        _write_record(memory_stream, {**reference, "memory": response.memory})
                        memory_totals.update(details.get("memory_stats", {}))
                        memory_count += 1
                    if response.debug is not None:
                        if debug_stream is None:
                            debug_stream = files.enter_context((output_dir / "debug.jsonl").open("w", encoding="utf-8"))
                        _write_record(debug_stream, {**reference, "windows": response.debug})
                else:
                    raw = response
                predicted = parse_answer(item.kind, raw, item.options)
                if predicted is None:
                    status = "unparseable"
                else:
                    status = "correct" if predicted == item.reference else "incorrect"

            record = {
                **details,
                "index": item.index,
                "source_id": item.source_id,
                "video_path": item.member,
                "query_time": item.time,
                "level1": item.category,
                "level2": item.task,
                "format": item.kind,
                "reference": item.reference,
                "prediction": predicted,
                "raw_response": raw,
                "status": status,
            }
            _write_record(stream, record)
            overall[status] += 1
            by_category[item.category][status] += 1
            by_task[item.category][item.task][status] += 1
            if item.index % 25 == 0 or item.index == len(questions):
                print(f"Scored {item.index}/{len(questions)} questions", flush=True)

    report = {
        "settings": settings,
        "overall": summarize(overall),
        "by_category": {category: summarize(counts) for category, counts in by_category.items()},
        "by_task": {
            category: {task: summarize(counts) for task, counts in tasks.items()}
            for category, tasks in by_task.items()
        },
    }
    if memory_count:
        report["memory"] = {
            "questions": memory_count,
            "totals": dict(memory_totals),
            "mean_per_question": {key: round(value / memory_count, 4) for key, value in memory_totals.items()},
        }
        windows = memory_totals["visual_calls"] + memory_totals["cache_hits"]
        if windows:
            report["memory"]["loop_window_rate"] = memory_totals["loop_windows"] / windows
            report["memory"]["token_limit_rate"] = memory_totals["token_limit_windows"] / windows
        if memory_totals["events"]:
            report["memory"]["timed_event_rate"] = memory_totals["timed_events"] / memory_totals["events"]
            report["memory"]["marked_event_rate"] = memory_totals["marked_events"] / memory_totals["events"]
    temporary = output_dir / ".metrics.json.part"
    try:
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(output_dir / "metrics.json")
    finally:
        temporary.unlink(missing_ok=True)
    return report
