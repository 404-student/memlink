import json
import math
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import evaluate_meminstream
from src.memlinkbench.continuous_memory import ContinuousMemory, parse_events
from src.memlinkbench.dataset import staging_directory
from src.memlinkbench.evaluation import Prediction, Question, evaluate, make_prompt, parse_answer
from src.memlinkbench.event_extraction import WindowCache, compact_cycles, looping_suffix
from src.memlinkbench.qwen import QwenBaseline
from src.memlinkbench.video import EmptyVideoWindow, SampledVideo


class ScriptedBackend:
    """Exercise the full pipeline without videos, model weights or third-party packages."""

    def __init__(self, visual, matches=(), video_end=None):
        self.visual = iter(visual)
        self.matches = iter(matches)
        self.video_end = video_end
        self.windows = []
        self.visual_prompts = []
        self.match_prompts = []
        self.qa_prompts = []

    def sample_clip(self, video, start, end):
        self.windows.append((start, end))
        if self.video_end is not None:
            end = min(end, self.video_end)
        if end <= start:
            raise EmptyVideoWindow("EOF")
        slots = math.ceil(end - start)
        return SampledVideo(None, start, end, 1, list(range(slots)), slots,
                            timestamps=tuple(start + i for i in range(slots)))

    def generate(self, prompt, *, clips=(), max_new_tokens=None, include_video_times=True, stop_when=None,
                 generation_stats=None):
        if clips:
            self.visual_prompts.append(prompt)
            return next(self.visual)
        if max_new_tokens is not None:
            self.match_prompts.append(prompt)
            return next(self.matches)
        self.qa_prompts.append(prompt)
        return "A"


VIDEO = Path("example.mp4")
QUESTION = "Which sample was measured?"


class ContinuousMemoryTests(unittest.TestCase):
    def test_early_stop_decodes_only_new_tokens_and_is_disabled_for_normal_answers(self):
        backend = QwenBaseline("qwen3-vl-8b")
        processor = Mock(video_token=None)
        processor.return_value = inputs = Mock()
        inputs.__getitem__ = Mock(return_value=SimpleNamespace(shape=(1, 17)))
        inputs.to.return_value = {}
        processor.batch_decode.return_value = ["repeat\n" * 6 + "rep"]
        backend._processor = processor
        backend._model = Mock()
        output = Mock(shape=(1, 49))
        output.__getitem__ = Mock(return_value="generated tokens")
        backend._model.generate.return_value = output
        modules = {
            "torch": SimpleNamespace(inference_mode=nullcontext),
            "transformers": SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list),
        }
        with patch.dict(sys.modules, modules):
            stats = {}
            backend.generate("extract", stop_when=looping_suffix, generation_stats=stats)
            self.assertEqual(stats["generated_tokens"], 32)
            stop, = backend._model.generate.call_args.kwargs["stopping_criteria"]
            self.assertTrue(stop(output, None))
            self.assertEqual(output.__getitem__.call_args.args[0][1], slice(17, None))
            self.assertFalse(stop(SimpleNamespace(shape=(1, 48)), None))
            backend.generate("answer")
            self.assertNotIn("stopping_criteria", backend._model.generate.call_args.kwargs)

    def test_stopped_generation_marks_uncertainty_and_keeps_raw_debug(self):
        class LoopBackend(ScriptedBackend):
            def generate(self, prompt, *, clips=(), stop_when=None, **kwargs):
                if clips:
                    response = "[3s] Holding a cup.\n" * 6 + "[3s] Hold"
                    assert stop_when(response)
                    return response
                return "A"

        result = ContinuousMemory(LoopBackend([]), save_debug=True)(VIDEO, 15, QUESTION)
        self.assertEqual(result.memory.count("Holding a cup"), 1)
        self.assertIn("count uncertain", result.memory)
        self.assertEqual(result.details["memory_stats"]["early_stops"], 1)
        self.assertEqual(result.debug[0]["response"].count("Holding a cup"), 6)

    def test_distinct_event_ids_keep_details_and_repeated_actions(self):
        backend = ScriptedBackend([
            '[2s] Lifts {black hoodie} printed "Guns N\' Roses".\n'
            '[9s] Lifts {white hoodie} printed "Snoopy".\n'
            '[21s] Lifts {beige hoodie} printed "LISTEN TO THE SILENCE".',
            '[0s] Score changes from 2-1 to 3-1.\n[00:04] B4 now reads =TRIM(VLOOKUP(B6,G4:H11,2,0)).',
        ])
        prompt = make_prompt(QUESTION, "choice", ("White", "Beige"))
        result = ContinuousMemory(backend)(VIDEO, 38, prompt)
        self.assertIn('V3 ~21s: Lifts beige hoodie printed "LISTEN TO THE SILENCE".', result.memory)
        self.assertIn("V4 ~30s: Score changes from 2-1 to 3-1.", result.memory)
        self.assertIn("V5 ~34s: B4 now reads =TRIM(VLOOKUP(B6,G4:H11,2,0)).", result.memory)
        self.assertEqual(result.details["memory_stats"]["timed_events"], 5)
        self.assertNotIn("hoodie", backend.visual_prompts[-1])
        self.assertIn("Select every correct option", prompt)
        self.assertTrue(backend.qa_prompts[0].endswith(prompt))
        self.assertEqual(parse_answer("choice", "A,B", ("White", "Beige")), ("A", "B"))

    def test_continuation_needs_adjacent_evidence_and_keeps_later_detail_at_later_time(self):
        backend = ScriptedBackend([
            "[27s] Lifts a {white box}.",
            "[1s] Turns the {white box} to reveal Oral-B.\n[18s] Picks up the {white box} again.",
            "[2s] Turns a {white box} over.",
        ], ["1 +A\n2 A", "1 +A"])
        result = ContinuousMemory(backend)(VIDEO, 66, QUESTION)
        self.assertEqual(len(backend.match_prompts), 2)
        self.assertIn("[boundary]", backend.match_prompts[0])
        self.assertIn("V2 ~31s (continues V1): Turns the white box to reveal Oral-B.", result.memory)
        self.assertIn("V3 ~48s (same item as V1): Picks up the white box again.", result.memory)
        self.assertIn("V4 ~62s: Turns a white box over.", result.memory)
        self.assertNotIn("Oral-B", result.memory.split("[30-60s]")[0])
        self.assertEqual(result.details["memory_stats"]["continuations"], 1)
        self.assertEqual(result.details["memory_stats"]["invalid_choices"], 1)

    def test_bad_timestamps_do_not_discard_evidence_or_leak_past_query(self):
        backend = ScriptedBackend(["[2s] Before\n[0s] Backwards\n[4s] Out of bounds\n3s: After"])
        result = ContinuousMemory(backend)(VIDEO, 4, QUESTION)
        self.assertIn("V2: Backwards", result.memory)
        self.assertIn("V3: Out of bounds", result.memory)
        self.assertIn("V4 ~3s: After", result.memory)
        self.assertEqual(result.details["memory_stats"]["invalid_times"], 2)

    def test_cycle_guard_keeps_distinct_times_short_repeats_and_new_evidence(self):
        cycle = ["person lifts cup", "person lowers cup"] * 4
        distinct = [f"[{i}s] Fills a cup." for i in range(8)]
        self.assertTrue(looping_suffix("\n".join(cycle) + "\nperson li"))
        self.assertFalse(looping_suffix("\n".join(distinct) + "\n"))
        self.assertFalse(looping_suffix("\n".join(cycle[:5]) + "\n"))
        self.assertEqual(compact_cycles(distinct), (distinct, 0))
        self.assertEqual(compact_cycles(["tap", "tap"]), (["tap", "tap"], 0))
        backend = ScriptedBackend(["\n".join(cycle + ["[28s] Label says R7."])])
        result = ContinuousMemory(backend)(VIDEO, 30, QUESTION)
        self.assertEqual(result.memory.count("person lifts cup"), 1)
        self.assertIn("Label says R7", result.memory)
        self.assertEqual(result.details["memory_stats"]["loop_lines_removed"], 6)
        self.assertEqual(result.details["memory_stats"]["loop_windows"], 1)

    def test_cache_only_reuses_exact_visual_window_and_is_question_independent(self):
        with staging_directory(Path.cwd(), ".window-test-") as root:
            video = root / "test.mp4"
            video.write_bytes(b"fixture")
            cache = WindowCache(root / "cache", "test", "model1")
            first = ScriptedBackend(["[1s] Red cup.", "[6s] A later fact."])
            ContinuousMemory(first, cache=cache)(video, 38, QUESTION)
            second = ScriptedBackend(["[1s] Earlier cutoff."])
            result = ContinuousMemory(second, cache=cache)(video, 33, "different question")
            self.assertEqual(second.windows, [(30, 33)])
            self.assertIn("Red cup", result.memory)
            self.assertNotIn("later fact", result.memory)
            self.assertEqual(result.details["memory_stats"]["cache_hits"], 1)
            self.assertEqual(result.details["memory_stats"]["visual_calls"], 1)
            hit = ContinuousMemory(ScriptedBackend([]), cache=cache)(video, 33, QUESTION)
            self.assertEqual(hit.memory, result.memory)
            self.assertEqual(hit.details["memory_stats"]["visual_calls"], 0)
            other = ScriptedBackend(["New response."])
            ContinuousMemory(other, cache=cache, memory_max_new_tokens=127)(video, 30, QUESTION)
            self.assertEqual(other.windows, [(0, 30)])

    def test_reads_each_window_once_and_preserves_action_count_and_order(self):
        backend = ScriptedBackend([
            "A | person in yellow | opens | wooden drawer\n"
            "A | person in yellow | removes | orange plate",
            "A | person in yellow | closes | the wooden drawer\n"
            "A | person in yellow | taps | green button\n"
            "A | person in yellow | taps | green button",
            "T | End of test",
        ])
        result = ContinuousMemory(backend)(VIDEO, 62.25, QUESTION)
        self.assertEqual(backend.windows, [(0, 30), (30, 60), (60, 62.25)])
        self.assertEqual(len(backend.visual_prompts), 3)
        self.assertFalse(backend.match_prompts)
        self.assertTrue(all(QUESTION not in text for text in backend.visual_prompts))
        self.assertEqual(result.answer, "A")
        self.assertIsNone(result.debug)
        self.assertIn(result.memory, backend.qa_prompts[0])
        self.assertIn(QUESTION, backend.qa_prompts[0])
        self.assertIn("[60-62.25s]", result.memory)
        self.assertIn("E1=wooden drawer (last: closed)", result.memory)
        self.assertIn("P1 removes orange plate", result.memory)
        self.assertNotIn("=orange plate", result.memory)
        self.assertLess(result.memory.index("P1 opens E1"), result.memory.index("P1 closes E1"))
        self.assertEqual(result.memory.count("P1 taps"), 2)
        stats = result.details["memory_stats"]
        self.assertEqual(stats["auto_links"], 2)
        self.assertEqual(stats["events"], 6)
        self.assertEqual(stats["bytes"], len(result.memory.encode("utf-8")))

    def test_exact_identifier_recovers_state_after_gap_without_matching_different_codes(self):
        backend = ScriptedBackend([
            "S | sample R7 | sealed",
            "S | sample R8 | unsealed",
            "A | operator | opens | marked sample R7",
        ])
        result = ContinuousMemory(backend, save_debug=True)(VIDEO, 90, QUESTION)
        self.assertEqual(len(backend.windows), 3)
        self.assertFalse(backend.match_prompts)
        self.assertEqual(result.debug[-1]["links"]["marked sample R7"], "E1")
        self.assertIn("E1=sample R7 (last: open)", result.memory)
        self.assertIn("E1: sealed", result.memory)
        self.assertEqual(result.details["memory_stats"]["new_tracks"], 2)

    def test_no_candidates_starts_tracks_locally_and_keeps_unrelated_objects_separate(self):
        backend = ScriptedBackend([
            "S | wall clock | 10:10\nS | blue plate | empty",
            "S | wooden desk | cluttered\nS | orange plate | clean\nS | paper with whale | folded",
        ])
        result = ContinuousMemory(backend, save_debug=True)(VIDEO, 42, QUESTION)
        self.assertFalse(backend.match_prompts)
        self.assertEqual(result.details["memory_stats"]["new_tracks"], 5)
        self.assertEqual(len(set(result.debug[-1]["links"].values())), 3)

    def test_one_text_batch_preserves_good_decisions_and_rejects_unknown_choices(self):
        backend = ScriptedBackend([
            "S | bottle | closed\nS | cup | on table\nS | box | empty\nS | bag | unpacked",
            "S | bottle | open\nS | cup | clean\nS | box | filled\nS | bag | missing",
        ], ["1 A\n2 NEW\n3 ?\n4 Z\n99 A"])
        result = ContinuousMemory(backend, save_debug=True)(VIDEO, 45, QUESTION)
        self.assertEqual(len(backend.visual_prompts), 2)
        self.assertEqual(len(backend.match_prompts), 1)
        self.assertNotIn(QUESTION, backend.match_prompts[0])
        self.assertEqual(result.debug[-1]["links"], {"bottle": "E1", "cup": "E5"})
        self.assertIn("E1=bottle (last: open)", result.memory)
        self.assertIn("box: filled", result.memory)
        self.assertIn("bag: missing", result.memory)
        self.assertNotIn("E3=box (last: filled)", result.memory)
        stats = result.details["memory_stats"]
        self.assertEqual((stats["model_links"], stats["uncertain"], stats["invalid_choices"]), (1, 1, 1))

    def test_candidate_ranking_and_no_forced_merge_on_bad_output(self):
        backend = ScriptedBackend([
            "S | glass bottle | full\nS | plastic bottle | closed",
            "A | person | tries to open | small plastic bottle",
        ], ["incomplete response"])
        result = ContinuousMemory(backend, history_top_k=1, save_debug=True)(VIDEO, 48, QUESTION)
        self.assertEqual(result.debug[1]["options"], [{"A": "E2"}])
        self.assertIn("person tries to open small plastic bottle", result.memory)
        self.assertEqual(result.details["memory_stats"]["invalid_choices"], 1)
        self.assertEqual(len(backend.match_prompts), 1)

    def test_learned_code_prevents_later_conflicting_link(self):
        backend = ScriptedBackend([
            "S | green sample | sealed",
            "S | green sample R7 | ready",
            "S | green sample R8 | spilled",
            "S | tube R7 | complete",
        ], ["A"])
        result = ContinuousMemory(backend, save_debug=True)(VIDEO, 100, QUESTION)
        self.assertEqual(result.debug[2]["links"]["green sample R8"], "E2")
        self.assertEqual(result.debug[3]["links"]["tube R7"], "E1")
        self.assertIn("E1 (green sample R7): ready", result.memory)
        self.assertIn("green sample R8: spilled", result.memory)
        self.assertEqual(len(backend.match_prompts), 1)

    def test_one_generic_candidate_cannot_absorb_conflicting_bottles(self):
        backend = ScriptedBackend([
            "S | bottle | empty",
            "S | red bottle | closed\nS | blue bottle | open",
        ], ["1 A\n2 A"])
        result = ContinuousMemory(backend, save_debug=True)(VIDEO, 54, QUESTION)
        self.assertEqual(result.debug[-1]["links"], {})
        self.assertEqual(result.details["memory_stats"]["uncertain"], 2)
        self.assertIn("red bottle: closed\nblue bottle: open", result.memory)

    def test_exact_eof_preserves_prior_windows_without_masking_missing_first_window(self):
        backend = ScriptedBackend(["S | box | closed"], video_end=30)
        result = ContinuousMemory(backend)(VIDEO, 35, QUESTION)
        self.assertEqual(result.memory, "[0-30s]\nbox: closed")
        self.assertEqual(result.details["memory_stats"]["visual_calls"], 1)
        with self.assertRaises(EmptyVideoWindow):
            ContinuousMemory(ScriptedBackend([], video_end=0))(VIDEO, 35, QUESTION)

    def test_natural_language_and_partial_lines_are_preserved_without_extra_calls(self):
        backend = ScriptedBackend(["The operator presses a switch.\nS | lamp\nT | 你好", ""])
        result = ContinuousMemory(backend)(VIDEO, 46, QUESTION)
        self.assertIn("The operator presses a switch.", result.memory)
        self.assertIn("S | lamp", result.memory)
        self.assertIn("你好", result.memory)
        self.assertEqual(result.details["memory_stats"]["raw_lines"], 2)
        self.assertEqual(result.details["memory_stats"]["empty_windows"], 1)
        self.assertEqual(result.details["memory_stats"]["new_tracks"], 0)
        self.assertFalse(backend.match_prompts)
        self.assertEqual(parse_events("1. A | - | pans across | the room")[0].render({}), "pans across the room")

    def test_no_memory_leaks_between_questions_and_stops_at_video_end(self):
        backend = ScriptedBackend(["T | first task", "T | different task"], video_end=12.5)
        predict = ContinuousMemory(backend)
        self.assertIn("[0-12.5s]", predict(VIDEO, 70, QUESTION).memory)
        second = predict(VIDEO, 60, QUESTION)
        self.assertNotIn("first task", second.memory)
        self.assertEqual(len(backend.visual_prompts), 2)
        self.assertEqual(predict(VIDEO, 0, QUESTION).memory, "")
        with self.assertRaises(ValueError):
            predict(VIDEO, float("nan"), QUESTION)


class EvaluationTests(unittest.TestCase):
    item = Question(2, "test-id", VIDEO, "test.mp4", 16, "category", "task", "choice",
                    ("A1", "B1"), ("A",), QUESTION)

    def test_cli_without_parser_and_debug_is_opt_in(self):
        for save_debug in (True, False):
            with self.subTest(save_debug=save_debug), staging_directory(Path.cwd(), ".eval-test-") as temp:
                output = temp / "results"
                command = ["evaluate", "--baseline", "continuous-memory", "--output-dir", str(output)]
                if save_debug:
                    command.append("--save-debug")
                backend = ScriptedBackend(["A | person | opens | green box"])
                with patch.object(sys, "argv", command), patch("builtins.print"), \
                     patch.object(evaluate_meminstream, "load_evaluation", return_value=[self.item]), \
                     patch.object(evaluate_meminstream, "QwenBaseline", return_value=backend):
                    evaluate_meminstream.main()

                def read(filename):
                    return json.loads((output / filename).read_text(encoding="utf-8"))

                result = read("predictions.jsonl")
                self.assertEqual(result["status"], "correct")
                self.assertTrue({"memory", "event_log", "state_table", "segments", "debug"}.isdisjoint(result))
                memory = read("memories.jsonl")
                self.assertEqual(memory["index"], 2)
                self.assertIn(memory["memory"], backend.qa_prompts[0])
                self.assertEqual((output / "debug.jsonl").exists(), save_debug)
                if save_debug:
                    self.assertIn("green box", read("debug.jsonl")["windows"][0]["response"])
                metrics = read("metrics.json")
                self.assertEqual(metrics["settings"]["segment_seconds"], 30)
                self.assertEqual(metrics["settings"]["overlap_seconds"], 0)
                self.assertNotIn("observation_parser_model", metrics["settings"])
                self.assertEqual(metrics["memory"]["totals"]["visual_calls"], 1)
                self.assertEqual(metrics["memory"]["mean_per_question"]["match_calls"], 0)

    def test_other_baselines_keep_inline_details(self):
        with staging_directory(Path.cwd(), ".eval-test-") as temp:
            output = temp / "results"
            result = Prediction("A", {"memories": ["sample"]})
            report = evaluate([self.item], lambda *_: result, output, settings={})
            self.assertNotIn("memory", report)
            self.assertEqual({p.name for p in output.iterdir()}, {"predictions.jsonl", "metrics.json"})
            row = json.loads((output / "predictions.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["memories"], ["sample"])


if __name__ == "__main__":
    unittest.main()
