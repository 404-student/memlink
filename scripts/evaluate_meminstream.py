"""Evaluate a Qwen-VL checkpoint on the two MemInStream task categories."""

from argparse import ArgumentParser
from pathlib import Path

from src.memlinkbench.continuous_memory import DEFAULT_HISTORY_TOP_K, ContinuousMemory
from src.memlinkbench.dataset import DEFAULT_DATASET_DIR
from src.memlinkbench.event_extraction import (
    DEFAULT_CONTINUOUS_MEMORY_TOKENS,
    EXTRACTION_VERSION,
    WINDOW_SECONDS,
    WindowCache,
)
from src.memlinkbench.evaluation import evaluate, load_evaluation
from src.memlinkbench.memory import DEFAULT_MEMORY_TOKENS, OVERLAP_SECONDS, SEGMENT_SECONDS, MemoryBaseline
from src.memlinkbench.qwen import MODEL_IDS, QwenBaseline


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_IDS, default="qwen2.5-vl-7b")
    parser.add_argument("--baseline", choices=("direct", "segment-memory", "linked-memory", "continuous-memory"),
                        default="direct")
    parser.add_argument("--model-path", help="Load the checkpoint from this local path instead of the default Hub ID.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, help="Write predictions and metrics to a new directory.")
    parser.add_argument("--sampling", choices=("recent", "prefix"), default="recent", help="Sampling mode for direct QA.")
    parser.add_argument("--num-frames", type=int, default=30, help="Maximum sampled frames per question for direct QA.")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum output tokens for the final answer.")
    parser.add_argument("--memory-max-new-tokens", type=int,
                        help=f"Memory tokens per window (256 for baselines, {DEFAULT_CONTINUOUS_MEMORY_TOKENS} "
                             "for continuous memory).")
    parser.add_argument("--history-top-k", type=int, default=DEFAULT_HISTORY_TOP_K,
                        help="Maximum candidate tracks per ambiguous entity (default: 6).")
    parser.add_argument("--save-debug", action="store_true",
                        help="Save raw window outputs and linking decisions to debug.jsonl for continuous memory.")
    parser.add_argument("--window-cache-dir", type=Path,
                        help="Reuse question-independent visual extractions across continuous memory runs.")
    parser.add_argument("--device", default="auto", help="Device such as auto, cuda:0, or cpu.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N matching questions.")
    args = parser.parse_args()

    direct = args.baseline == "direct"
    continuous = args.baseline == "continuous-memory"
    memory_tokens = args.memory_max_new_tokens
    if memory_tokens is None:
        memory_tokens = DEFAULT_CONTINUOUS_MEMORY_TOKENS if continuous else DEFAULT_MEMORY_TOKENS
    run_suffix = f"{args.sampling}-{args.num_frames}f" if direct else args.baseline
    output = (args.output_dir or Path("results") / f"{args.model}-{run_suffix}").expanduser()
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new --output-dir.")
    if args.max_new_tokens <= 0 or (direct and args.num_frames <= 0):
        parser.error("The answer token and direct frame limits must be positive.")
    if not direct and memory_tokens <= 0:
        parser.error("--memory-max-new-tokens must be positive.")
    if continuous and not 1 <= args.history_top_k <= 26:
        parser.error("--history-top-k must be between 1 and 26 for letter choices.")
    if args.save_debug and not continuous:
        parser.error("--save-debug is only available for continuous-memory.")
    if args.window_cache_dir and not continuous:
        parser.error("--window-cache-dir is only available for continuous-memory.")

    try:
        questions = load_evaluation(args.dataset_dir, args.limit)
        if not any(item.reference is not None for item in questions):
            raise ValueError("The selected questions contain no valid automatically scorable answers.")
        backend = QwenBaseline(
            args.model,
            model_path=args.model_path,
            device=args.device,
            num_frames=args.num_frames if direct else 30,
            sampling=args.sampling if direct else "recent",
            max_new_tokens=args.max_new_tokens,
        )
        settings = {
            "baseline": args.baseline,
            "model": args.model,
            "checkpoint": args.model_path or MODEL_IDS[args.model],
            "dataset_dir": str(args.dataset_dir.expanduser().resolve()),
            "max_new_tokens": args.max_new_tokens,
            "device": args.device,
            "limit": args.limit,
        }
        if direct:
            predict = backend
            settings.update(sampling=args.sampling, num_frames=args.num_frames)
        elif continuous:
            cache = None
            if args.window_cache_dir:
                checkpoint = (str(Path(args.model_path).expanduser().resolve())
                              if args.model_path else MODEL_IDS[args.model])
                cache = WindowCache(args.window_cache_dir, args.model, checkpoint)
            predict = ContinuousMemory(backend, history_top_k=args.history_top_k,
                                       memory_max_new_tokens=memory_tokens, save_debug=args.save_debug, cache=cache)
            settings.update(segment_seconds=WINDOW_SECONDS, overlap_seconds=0, fps=1,
                            memory_max_new_tokens=memory_tokens, history_top_k=args.history_top_k,
                            extraction=EXTRACTION_VERSION, linking="timed_event_links", save_debug=args.save_debug,
                            window_cache_dir=str(cache.directory.resolve()) if cache else None)
        else:
            settings.update(segment_seconds=SEGMENT_SECONDS, overlap_seconds=OVERLAP_SECONDS,
                            fps=1, memory_max_new_tokens=memory_tokens)
            linked = args.baseline == "linked-memory"
            predict = MemoryBaseline(backend, linked=linked, memory_max_new_tokens=memory_tokens)
            if linked:
                settings["similarity"] = "tfidf_cosine"
        report = evaluate(questions, predict, output, settings=settings)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")

    for name, result in (("Overall", report["overall"]), *report["by_category"].items()):
        accuracy = f"{result['accuracy']:.2%}" if result["scored"] else "N/A"
        print(f"{name}: {accuracy} ({result['correct']}/{result['scored']}, {result['excluded']} excluded)")
    if "memory" in report:
        mean = report["memory"]["mean_per_question"]
        print(f"Mean memory per question: {mean['memory_seconds']:.2f}s, {mean['bytes']:.0f} bytes, "
              f"{mean['visual_calls']:.1f} visual calls, {mean['match_calls']:.1f} text matching calls")
    print(f"Predictions and metrics written to {output.resolve()}")


if __name__ == "__main__":
    main()
