"""Bounded, presentation-timestamp-aware video sampling for Qwen."""

from __future__ import annotations

import math
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray


# Match the per-frame pixel budget in the released MemInStream Qwen evaluator.
_MAX_PIXELS = 153_664


class EmptyVideoWindow(ValueError):
    """No frames in this interval, e.g. a final window starting exactly at EOF."""


@dataclass
class SampledVideo:
    frames: ndarray  # uint8 RGB, (time, height, width, channels)
    start: float
    end: float
    fps: float
    indices: list[int]
    total_slots: int
    timestamps: tuple[float, ...] = ()  # Original-video PTS for each retained frame, in seconds.


def _frame_size(width: int, height: int, factor: int) -> tuple[int, int]:
    scale = min(1.0, math.sqrt(_MAX_PIXELS / (width * height)))
    width = max(factor, int(width * scale / factor) * factor)
    height = max(factor, int(height * scale / factor) * factor)
    if width * height > _MAX_PIXELS:
        if width >= height:
            width = _MAX_PIXELS // (height * factor) * factor
        else:
            height = _MAX_PIXELS // (width * factor) * factor
    return width, height


def sample_video(
    path: Path,
    query_time: float,
    *,
    num_frames: int,
    sampling: str,
    spatial_factor: int,
    max_visual_tokens: int,
) -> SampledVideo:
    """Keep the first available frame in each sampling bin, strictly before the query."""
    if not math.isfinite(query_time) or query_time <= 0:
        raise ValueError("query_time must be finite and greater than zero")

    query = Fraction(str(query_time))
    start = max(Fraction(0), query - num_frames) if sampling == "recent" else Fraction(0)
    return _sample_window(
        path,
        start,
        query,
        prefix_frames=None if sampling == "recent" else num_frames,
        spatial_factor=spatial_factor,
        max_visual_tokens=max_visual_tokens,
        window=f"before {query_time}s in the {sampling} window",
    )


def sample_video_clip(
    path: Path,
    start: float,
    end: float,
    *,
    spatial_factor: int,
    max_visual_tokens: int,
) -> SampledVideo:
    """Sample one frame per second from the half-open window, bounded by video EOF."""
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise ValueError("Clip bounds must be finite and satisfy 0 <= start < end")

    return _sample_window(
        path,
        Fraction(str(start)),
        Fraction(str(end)),
        prefix_frames=None,
        spatial_factor=spatial_factor,
        max_visual_tokens=max_visual_tokens,
        window=f"in the [{start}, {end}) window",
    )


def _sample_window(
    path: Path,
    start: Fraction,
    end: Fraction,
    *,
    prefix_frames: int | None,
    spatial_factor: int,
    max_visual_tokens: int,
    window: str,
) -> SampledVideo:
    if not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")

    import av
    import numpy as np

    frames, indices, timestamps = [], [], []
    with ExitStack() as stack:
        container = stack.enter_context(av.open(str(path)))
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = container.streams.video[0]
        time_base = stream.time_base
        if not time_base or time_base <= 0:
            raise ValueError(f"Video stream has no usable time base: {path}")
        stream_start = stream.start_time * time_base if stream.start_time is not None else None
        origin = (
            Fraction(container.start_time, av.time_base)
            if container.start_time is not None
            else stream_start or Fraction(0)
        )
        if stream.duration and stream.duration > 0:
            video_start = origin if stream_start is None else stream_start
            end = min(end, video_start + stream.duration * time_base - origin)
        if end <= start:
            raise EmptyVideoWindow(f"No video frames {window} of {path}")

        interval = Fraction(1) if prefix_frames is None else max(time_base, end / prefix_frames)
        if start > 0 and (stream_start is None or origin + start > stream_start):
            try:
                offset = math.floor((origin + start) / time_base)
                container.seek(offset, stream=stream, backward=True)
            except av.FFmpegError:
                # Reopen to decode from the beginning if the MP4 index cannot seek.
                container = stack.enter_context(av.open(str(path)))
                stream = container.streams.video[0]

        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            timestamp = frame.pts * frame.time_base - origin
            if timestamp < start:
                continue
            if timestamp >= end:
                break
            slot = (timestamp - start) // interval
            if indices and slot <= indices[-1]:
                continue

            if not frames:
                width, height = _frame_size(frame.width, frame.height, spatial_factor)
                tokens_per_pair = (width // spatial_factor) * (height // spatial_factor)
            # Both processors group pairs of frames and pad an odd tail internally.
            if ((len(frames) + 2) // 2) * tokens_per_pair > max_visual_tokens:
                raise ValueError("Sampled video exceeds the token budget. Lower num_frames.")
            rgb = frame.reformat(width=width, height=height, format="rgb24")
            frames.append(rgb.to_ndarray())
            indices.append(slot)
            timestamps.append(float(timestamp))

    if not frames:
        raise EmptyVideoWindow(f"No timestamped frames {window} of {path}")
    return SampledVideo(
        frames=np.stack(frames),
        start=float(start),
        end=float(end),
        fps=float(1 / interval),
        indices=indices,
        total_slots=math.ceil((end - start) / interval),
        timestamps=tuple(timestamps),
    )
