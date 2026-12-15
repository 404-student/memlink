import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from src.memlinkbench.dataset import staging_directory
from src.memlinkbench.observations import LocalObservationParser, ObservationExtractor
from src.memlinkbench.video import SampledVideo


def clip(start, end, timestamps):
    return SampledVideo(
        frames=tuple(timestamps), start=start, end=end, fps=1,
        indices=[int(time - start) for time in timestamps],
        total_slots=int(end - start + 1), timestamps=tuple(timestamps),
    )


class ObservationExtractorTests(unittest.TestCase):
    def test_visual_facts_are_grounded_using_program_selected_windows(self):
        replies = iter(["A blue cup marked R7.", "The operator presses measure."])
        windows = []

        class Backend:
            def generate(self, prompt, *, clips, max_new_tokens, include_video_times):
                self_test.assertFalse(include_video_times)
                self_test.assertNotIn("frame numbers", prompt)
                _, window = clips[0]
                windows.append(window)
                return next(replies)

        def parse(texts):
            self.assertEqual(texts, {"w1": "A blue cup marked R7.", "w2": "The operator presses measure."})
            return json.dumps({"observations": [
                {"window": "w2", "kind": "action", "description": "presses measure", "labels": []},
                {"window": "w1", "kind": "object", "description": "blue cup marked R7", "labels": ["R7", "R", "R9"]},
                {"window": "w1", "kind": "object", "description": "invented red cup", "labels": []},
                {"window": "w9", "kind": "action", "description": "presses measure", "labels": []},
            ]})

        self_test = self
        result = ObservationExtractor(Backend(), parse)(
            clip(60, 68.25, [60.25, 62.0, 65.25, 68.0]), previous_end=63,
        )
        self.assertEqual([(window.start, window.end) for window in windows], [(60, 63), (63, 68.25)])
        self.assertEqual([window.indices for window in windows], [[0, 2], [2, 5]])
        self.assertEqual(list(result.observations), ["o1", "o2"])
        self.assertEqual(result.observations["o1"].observed_at, [60.25, 62.0])
        self.assertEqual(result.observations["o1"].labels, ["R7"])
        self.assertEqual(result.observations["o2"].observed_at, [65.25, 68.0])
        self.assertEqual(result.rejected, 2)
        self.assertIsNone(result.error)

    def test_empty_valid_parser_response_is_reported(self):
        class Backend:
            def generate(self, prompt, **kwargs):
                return "A green lamp."

        result = ObservationExtractor(Backend(), lambda _: '{"observations":[]}')(
            clip(0, 1, [0.25]), previous_end=0,
        )
        self.assertFalse(result.observations)
        self.assertTrue(result.error)
        self.assertEqual(result.windows[0]["text"], "A green lamp.")
        self.assertEqual(result.parser_response, '{"observations":[]}')

    def test_blank_visual_response_does_not_invoke_parser(self):
        class Backend:
            def generate(self, prompt, **kwargs):
                return ""

        def parse(texts):
            self.fail("The parser received no visual facts.")

        result = ObservationExtractor(Backend(), parse)(clip(0, 1, [0.25]), previous_end=0)
        self.assertFalse(result.observations)
        self.assertIn("empty", result.error.lower())


class LocalObservationParserTests(unittest.TestCase):
    @patch("subprocess.Popen")
    def test_local_fp8_checkpoint_reuses_an_offline_worker(self, launch):
        process = launch.return_value
        process.stdout = io.StringIO('{"ready": true}\n{"text": "first"}\n{"text": "second"}\n')
        with staging_directory(Path.cwd(), ".observation-test-") as path:
            config = path / "config.json"
            config.write_text('{"model_type": "qwen3_5", "quantization_config": {"quant_method": "fp8"}}',
                              encoding="utf-8")
            shard = "model-00001-of-00001.safetensors"
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"lm_head.weight": shard}}), encoding="utf-8",
            )
            (path / shard).write_bytes(b"fixture")
            python = path / "parser-env" / "python"
            parser = LocalObservationParser(config, python=python, device="cuda:0")
            try:
                self.assertEqual(parser({"w1": "Blue lamp."}), "first")
                self.assertEqual(parser({"w2": "Red light."}), "second")
            finally:
                parser.close()

        launch.assert_called_once()
        command = launch.call_args.args[0]
        self.assertEqual(command[0], str(python))
        self.assertEqual(command[-2:], [str(path), "cuda:0"])
        self.assertEqual(launch.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
        prompts = [json.loads(call.args[0]) for call in process.stdin.write.call_args_list]
        self.assertIn('"w1": "Blue lamp."', prompts[0])
        self.assertIn('"w2": "Red light."', prompts[1])
        process.stdin.close.assert_called_once()

    @patch("subprocess.Popen")
    def test_missing_checkpoint_weights_are_reported_before_loading(self, launch):
        with staging_directory(Path.cwd(), ".observation-test-") as path:
            (path / "config.json").write_text(
                '{"model_type": "qwen3_5", "quantization_config": {"quant_method": "fp8"}}', encoding="utf-8",
            )
            with self.assertRaisesRegex(FileNotFoundError, r"model\.safetensors"):
                LocalObservationParser(path)
        launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
