"""Run the local Qwen3.8 checkpoint with a separate Transformers installation."""

from __future__ import annotations

from contextlib import redirect_stdout, suppress
import json
import os
from pathlib import Path
import subprocess
import sys


def _check_checkpoint(path: Path) -> None:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    quantization = config.get("quantization_config") if isinstance(config, dict) else None
    if (not isinstance(quantization, dict) or quantization.get("quant_method") != "fp8"
            or config.get("model_type") != "qwen3_5"):
        raise ValueError(f"Expected a Qwen3.8-27B checkpoint with fine-grained FP8 weights in {path}")

    index = path / "model.safetensors.index.json"
    shards = {"model.safetensors"}
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        weights = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weights, dict) or not weights or any(not isinstance(name, str) for name in weights.values()):
            raise ValueError(f"Invalid checkpoint weight map in {index}")
        shards = set(weights.values())
    for name in sorted(shards):
        shard = path / name
        if not shard.is_file() or not shard.stat().st_size:
            raise FileNotFoundError(f"Observation parser weight shard is missing or empty: {shard}")


class TransformersObservationParser:
    """Reuse an offline worker in a different Python environment from the video model."""

    def __init__(self, path: Path, *, device: str, python: Path | None) -> None:
        _check_checkpoint(path)
        executable = str(python.expanduser().absolute()) if python is not None else sys.executable
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
            # Convert shards sequentially to bound temporary GPU allocations during loading.
            "HF_DEACTIVATE_ASYNC_LOAD": "1",
        }
        self._process = subprocess.Popen(
            [executable, "-B", "-u", "-m", "src.memlinkbench.hf_observation_parser", str(path), device],
            cwd=Path(__file__).resolve().parents[2], env=env, encoding="utf-8",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            if self._receive() != {"ready": True}:
                raise RuntimeError("Unexpected startup response from the local observation parser.")
        except BaseException:
            self.close()
            raise

    def _receive(self) -> dict:
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("The local observation parser exited before replying. Check its stderr output.")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"Local observation parser failed: {reply['error']}")
        return reply

    def __call__(self, prompt: str) -> str:
        try:
            self._process.stdin.write(json.dumps(prompt) + "\n")
            self._process.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("The local observation parser exited. Check its stderr output.") from exc
        return self._receive()["text"]

    def close(self) -> None:
        with suppress(OSError):
            self._process.stdin.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        finally:
            self._process.stdout.close()


def _load_generator(path: str, device: str):
    from .observations import _PARSER_MAX_NEW_TOKENS, _PARSER_SCHEMA

    try:
        import torch
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_token_enforcer_tokenizer_data,
            build_transformers_prefix_allowed_tokens_fn,
        )
        from transformers import AutoTokenizer, FineGrainedFP8Config, Qwen3_5ForConditionalGeneration
    except ImportError as exc:
        raise ImportError(
            "Use --observation-parser-python with the separate FP8 parser environment described in README.md. "
            f"Python {sys.executable}: {exc}"
        ) from exc

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading the local observation parser on {device} in BF16 from {path}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, use_safetensors=True, device_map={"": device}, dtype=torch.bfloat16,
        quantization_config=FineGrainedFP8Config(dequantize=True),
    ).eval()
    if model.device.type == "cuda":
        torch.cuda.empty_cache()

    def generate(prompt: str) -> str:
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
        prefix = build_transformers_prefix_allowed_tokens_fn(tokenizer_data, JsonSchemaParser(_PARSER_SCHEMA))
        with torch.inference_mode():
            output = model.generate(
                **inputs, prefix_allowed_tokens_fn=prefix, max_new_tokens=_PARSER_MAX_NEW_TOKENS,
                do_sample=False, temperature=None, top_k=None, top_p=None, return_dict_in_generate=False,
            )
        return tokenizer.decode(
            output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False,
        ).strip()

    return generate


def _serve(path: str, device: str) -> int:
    replies = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            generate = _load_generator(path, device)
            print('{"ready": true}', file=replies, flush=True)
            for line in sys.stdin:
                text = generate(json.loads(line))
                print(json.dumps({"text": text}), file=replies, flush=True)
        except BrokenPipeError:
            return 1
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=replies, flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(_serve(*sys.argv[1:]))
