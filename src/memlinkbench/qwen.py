"""Local Transformers backend for the bounded MemInStream Qwen baselines."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property
from pathlib import Path

from .video import SampledVideo, sample_video, sample_video_clip

MODEL_IDS = {
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen3-vl-8b": "Qwen/Qwen3-VL-8B-Instruct",
}

_MAX_TOTAL_TOKENS = 32_768


class QwenBaseline:
    """Generate from text and optional clips using a local Qwen checkpoint."""

    def __init__(
        self,
        model_key: str,
        *,
        model_path: str | None = None,
        device: str = "auto",
        num_frames: int = 30,
        sampling: str = "recent",
        max_new_tokens: int = 32,
    ) -> None:
        if model_key not in MODEL_IDS:
            raise ValueError(f"Unknown model_key {model_key!r}. Choose from {', '.join(MODEL_IDS)}.")
        if sampling not in {"recent", "prefix"}:
            raise ValueError("sampling must be 'recent' or 'prefix'")
        if type(num_frames) is not int or num_frames < 1:
            raise ValueError("num_frames must be a positive integer")
        if type(max_new_tokens) is not int or not 0 < max_new_tokens < _MAX_TOTAL_TOKENS:
            raise ValueError(f"max_new_tokens must be an integer between 1 and {_MAX_TOTAL_TOKENS - 1}")

        self._qwen25 = model_key == "qwen2.5-vl-7b"
        self._checkpoint = str(Path(model_path).expanduser()) if model_path is not None else MODEL_IDS[model_key]
        self._local_files_only = model_path is not None
        self._device_map = "auto" if device == "auto" else {"": device}
        self._num_frames = num_frames
        self._sampling = sampling
        self._max_new_tokens = max_new_tokens

    @cached_property
    def _processor(self):
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(self._checkpoint, local_files_only=self._local_files_only)

    @cached_property
    def _model(self):
        from transformers import Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration

        model_class = Qwen2_5_VLForConditionalGeneration if self._qwen25 else Qwen3VLForConditionalGeneration
        return model_class.from_pretrained(
            self._checkpoint,
            local_files_only=self._local_files_only,
            device_map=self._device_map,
            dtype="auto",
        ).eval()

    def __call__(self, video_path: Path, query_time: float, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        clip = sample_video(
            video_path,
            query_time,
            num_frames=self._num_frames,
            sampling=self._sampling,
            spatial_factor=28 if self._qwen25 else 32,
            max_visual_tokens=_MAX_TOTAL_TOKENS - self._max_new_tokens,
        )

        scope = (
            f"The video is sampled from original-video time {clip.start:.3f}s up to {clip.end:.3f}s. "
            f"The question is asked at {query_time:.3f}s. "
            f"Video timestamps are clip-local. Add {self._timestamp_offset(clip):.3f}s for original-video time."
        )
        content = [
            {"type": "video", "video": "sampled-clip"},
            {"type": "text", "text": f"{scope}\n\n{prompt}"},
        ]
        return self._generate(content, (clip,), self._max_new_tokens)

    def sample_clip(self, path: Path, start: float, end: float) -> SampledVideo:
        """Sample an explicit, half-open interval at 1 FPS."""
        return sample_video_clip(
            path,
            start,
            end,
            spatial_factor=28 if self._qwen25 else 32,
            max_visual_tokens=_MAX_TOTAL_TOKENS,
        )

    def generate(
        self,
        prompt: str,
        *,
        clips: Sequence[tuple[str, SampledVideo]] = (),
        max_new_tokens: int | None = None,
        include_video_times: bool = True,
        stop_when: Callable[[str], bool] | None = None,
        generation_stats: dict[str, int] | None = None,
    ) -> str:
        """Generate from the prompt and up to two already-sampled, labeled clips."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        if len(clips) > 2:
            raise ValueError("generate accepts at most two video clips")
        if max_new_tokens is None:
            max_new_tokens = self._max_new_tokens
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")

        content = []
        videos = []
        for label, clip in clips:
            scope = f"{label}\n"
            if include_video_times:
                scope += (
                    f"Original-video interval: [{clip.start:.3f}s, {clip.end:.3f}s). "
                    f"Video timestamps are clip-local. Add {self._timestamp_offset(clip):.3f}s for original-video time.\n"
                )
            content.extend((
                {"type": "text", "text": scope},
                {"type": "video", "video": "sampled-clip"},
            ))
            videos.append(clip)
        content.append({"type": "text", "text": f"\n\n{prompt}" if videos else prompt})
        return self._generate(content, videos, max_new_tokens, stop_when=stop_when, generation_stats=generation_stats)

    def _timestamp_offset(self, clip: SampledVideo) -> float:
        # Qwen2.5 counts from the first retained frame at the sampling cadence.
        return clip.start + clip.indices[0] / clip.fps if self._qwen25 else clip.start

    def _generate(
        self, content: list[dict[str, str]], clips: Sequence[SampledVideo], max_new_tokens: int,
        *, stop_when: Callable[[str], bool] | None = None,
        generation_stats: dict[str, int] | None = None,
    ) -> str:
        import torch

        processor = self._processor
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if clips:
            if self._qwen25:
                fps = [clip.fps for clip in clips]
                video_kwargs = {"fps": fps[0] if len(fps) == 1 else fps}
            else:
                # Qwen3 pads odd frame-index lists in place when building timestamps.
                video_kwargs = {"video_metadata": [
                    {
                        "total_num_frames": clip.total_slots,
                        "fps": clip.fps,
                        "duration": clip.end - clip.start,
                        "frames_indices": clip.indices.copy(),
                    }
                    for clip in clips
                ]}
            inputs = processor(
                text=[text],
                videos=[torch.from_numpy(clip.frames).permute(0, 3, 1, 2) for clip in clips],
                do_sample_frames=False,
                do_resize=False,
                return_tensors="pt",
                **video_kwargs,
            )
            inputs.pop("video_metadata", None)
        else:
            video_token = getattr(processor, "video_token", None)
            if isinstance(video_token, str) and video_token and video_token in text:
                raise ValueError("Text-only generation cannot contain a video placeholder token")
            inputs = processor(text=[text], return_tensors="pt", truncation=False)

        prompt_tokens = inputs["input_ids"].shape[1]
        total_tokens = prompt_tokens + max_new_tokens
        if clips and total_tokens > _MAX_TOTAL_TOKENS:
            raise ValueError(f"Input and generation exceed the {_MAX_TOTAL_TOKENS}-token budget. Lower num_frames.")

        model = self._model
        if not clips:
            config = getattr(model, "config", None)
            text_config = getattr(config, "text_config", config)
            context_limit = getattr(text_config, "max_position_embeddings", None)
            if isinstance(context_limit, int) and 0 < context_limit < total_tokens:
                raise ValueError(f"Input and generation exceed the checkpoint's {context_limit}-token context.")

        generation_kwargs = {}
        if stop_when is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class CheckGeneratedText(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    # This backend generates one sequence. Check periodically to avoid decoding
                    # and synchronizing the GPU for every token. Never inspect prompt tokens.
                    length = input_ids.shape[1] - prompt_tokens
                    if length < 32 or length % 16:
                        return False
                    generated = processor.batch_decode(
                        input_ids[:, prompt_tokens:], skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )[0]
                    return stop_when(generated)

            generation_kwargs["stopping_criteria"] = StoppingCriteriaList([CheckGeneratedText()])

        with torch.inference_mode():
            output = model.generate(
                **inputs.to(model.device),
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=False,
                **generation_kwargs,
            )
        if generation_stats is not None:
            generation_stats["generated_tokens"] = output.shape[1] - prompt_tokens
        return processor.batch_decode(
            output[:, prompt_tokens:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
