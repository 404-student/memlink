import json
from pathlib import Path
import unittest

from src.memlinkbench import continuous_memory as memory
from src.memlinkbench.video import SampledVideo


def observation(number, kind, description, frame, labels=()):
    return {"id": f"o{number}", "kind": kind, "description": description,
            "frames": [frame, frame], "labels": list(labels)}


def extraction(*observations):
    return {"observations": list(observations)}


def proposal(**changes):
    return {"reuse": {}, "links": {}, "events": [], "updates": [], "resolutions": [], **changes}


class ScriptedBackend:
    """Provide model replies and sparse frames without loading a checkpoint."""

    def __init__(self, timestamps, replies):
        self.timestamps = iter(timestamps)
        self.replies = iter(replies)
        self.windows = []
        self.calls = []

    def sample_clip(self, video, start, end):
        timestamps = next(self.timestamps)
        self.windows.append((start, end))
        return SampledVideo(None, start, end, 1, [int(time - start) for time in timestamps],
                            int(end - start + 1), timestamps=timestamps)

    def generate(self, prompt, *, clips=(), max_new_tokens=None):
        self.calls.append((prompt, clips))
        reply = next(self.replies)
        return json.dumps(reply) if isinstance(reply, dict) else reply


class ContinuousMemoryTests(unittest.TestCase):
    def test_overlap_reuses_facts_and_later_evidence_resolves_old_identity(self):
        backend = ScriptedBackend(
            [(2.04, 61.0, 62.0), (62.0, 65.0, 67.0)],
            [
                extraction(observation(1, "object", "blue sample marked R7", 1, ["R7"]),
                           observation(2, "object", "blue sample with label hidden", 2),
                           observation(3, "action", "operator calibrates the meter", 3)),
                proposal(
                    links={"o1": {"target": "new"},
                           "o2": {"target": "pending", "clue": "Read the blue sample's label."}},
                    updates=[{"target": "t1", "observations": ["o3"],
                              "set": {"goal": "Measure sample",
                                      "rules": ["After calibration, pressing measure starts a formal measurement."],
                                      "progress": "calibrated", "related": ["o1"]}}],
                ),
                extraction(observation(1, "action", "operator finishes calibrating", 1),
                           observation(2, "object", "blue sample marked R7", 2, ["R7"]),
                           observation(3, "action", "operator presses measure", 3)),
                proposal(
                    reuse={"o1": "L3"},
                    links={"o2": {"target": "E1", "history": ["L1"]}},
                    events=[{"observations": ["o1"], "text": "repeat of calibration"},
                            {"observations": ["o2", "o3"], "related": ["T1"],
                             "text": "formal measurement of R7", "history": ["L4"]}],
                    updates=[{"target": "T1", "observations": ["o3"], "set": {"progress": "measured"}}],
                    resolutions=[{"pending": "L2", "target": "o2", "observations": ["o2"]}],
                ),
                "A",
            ],
        )
        prediction = memory.ContinuousMemory(backend)(Path("example.mp4"), 68.25, "What happened?")
        self.assertEqual(prediction.answer, "A")
        self.assertEqual(backend.windows, [(0, 63), (60, 68.25)])
        self.assertIn("2.04", backend.calls[0][0])
        self.assertIn("After calibration", backend.calls[3][0])
        self.assertNotIn("What happened?", backend.calls[3][0])
        self.assertFalse(backend.calls[-1][1])
        self.assertIn("formal measurement of R7", backend.calls[-1][0])
        self.assertEqual(prediction.details["segments"][1]["reused_observations"], {"o1": "L3"})

        state = prediction.details["state_table"]
        self.assertEqual(set(state), {"E1", "T1"})
        self.assertEqual(state["T1"]["fields"]["progress"]["value"], "measured")
        self.assertEqual(state["T1"]["fields"]["related"]["value"], ["E1"])
        logs = {entry["id"]: entry for entry in prediction.details["event_log"]}
        self.assertEqual(logs["L1"]["observed_at"], [2.04, 2.04])
        self.assertEqual(logs["L2"]["related_ids"], [])
        self.assertIn("pending", logs["L2"])
        revision = next(entry for entry in logs.values() if entry["kind"] == "resolution")
        self.assertEqual(revision["resolves"], "L2")
        self.assertEqual(revision["observed_at"], [61, 61])
        self.assertEqual(revision["written_at"], 68.25)
        self.assertEqual(revision["related_ids"], ["E1"])
        self.assertEqual(revision["evidence"], ["L2", "L5"])
        self.assertEqual([entry["interpretation"] for entry in logs.values() if entry["kind"] == "event"],
                         ["formal measurement of R7"])

    def test_invalid_patch_retries_without_leaking_state_or_log_ids(self):
        first = extraction(observation(1, "object", "green lamp", 1))
        new_entity = {"o1": {"target": "new"}}
        invalid = proposal(links=new_entity, updates=[
            {"target": "o1", "observations": ["o1"], "set": {"state": "on"}},
            {"target": "E999", "observations": ["o1"], "set": {"state": "broken"}},
        ])
        backend = ScriptedBackend([(0.0,)], [first, invalid, proposal(links=new_entity), "A"])
        details = memory.ContinuousMemory(backend)(Path("example.mp4"), 0.5, "Question").details
        self.assertEqual(set(details["state_table"]), {"E1"})
        self.assertEqual(details["state_table"]["E1"]["fields"], {})
        self.assertEqual([entry["id"] for entry in details["event_log"]], ["L1"])
        self.assertIn("E999", backend.calls[2][0])

    def test_failed_alignment_keeps_grounded_observations_pending(self):
        observations = extraction(observation(1, "object", "green lamp", 1))
        invalid = proposal(links={"o1": {"target": "E999"}})
        backend = ScriptedBackend([(0.0,)], [observations, invalid, invalid, "A"])
        details = memory.ContinuousMemory(backend)(Path("example.mp4"), 0.5, "Question").details
        self.assertFalse(details["state_table"])
        self.assertIn("pending", details["event_log"][0])
        self.assertIn("E999", details["segments"][0]["errors"]["alignment"])

    def test_evidence_cannot_refer_to_unsampled_frames(self):
        backend = ScriptedBackend(
            [(0.0,)],
            [extraction(observation(1, "action", "switch thrown after question", 2)),
             extraction(observation(1, "text", "OFF", 1)), proposal(), "A"],
        )
        details = memory.ContinuousMemory(backend)(Path("example.mp4"), 0.5, "Question").details
        self.assertEqual([entry["fact"] for entry in details["event_log"]], ["OFF"])
        self.assertEqual(backend.windows, [(0, 0.5)])

    def test_newly_reported_overlap_does_not_revert_newer_state(self):
        backend = ScriptedBackend(
            [(60.0, 62.0), (60.0, 62.0, 65.0)],
            [
                extraction(observation(1, "object", "R7 lid shut", 2, ["R7"])),
                proposal(links={"o1": {"target": "new"}},
                         updates=[{"target": "o1", "observations": ["o1"], "set": {"state": "closed"}}]),
                extraction(observation(1, "object", "R7 lid open", 1, ["R7"])),
                proposal(links={"o1": {"target": "E1"}},
                         updates=[{"target": "o1", "observations": ["o1"], "set": {"state": "open"}}]),
                "A",
            ],
        )
        details = memory.ContinuousMemory(backend)(Path("example.mp4"), 66, "Question").details
        current = details["state_table"]["E1"]["fields"]["state"]
        self.assertEqual(current["value"], "closed")
        self.assertIn({"state": "open"}, [entry.get("changes") for entry in details["event_log"]])

    def test_later_rule_can_resolve_an_earlier_event_meaning(self):
        backend = ScriptedBackend(
            [(40.0,), (66.0,)],
            [
                extraction(observation(1, "action", "operator presses the measure button", 1)),
                proposal(events=[{"observations": ["o1"], "text": "purpose of button press unclear",
                                  "pending": {"clue": "look for the measure button rule"}}]),
                extraction(observation(1, "text", "Measure button starts the timed trial", 1)),
                proposal(
                    updates=[{"target": "t1", "observations": ["o1"], "set": {
                        "goal": "Timed trial", "rules": ["Measure starts the trial."]}}],
                    resolutions=[{"pending": "L2", "target": "t1", "observations": ["o1"],
                                  "text": "The earlier button press started the timed trial."}],
                ),
                "A",
            ],
        )
        details = memory.ContinuousMemory(backend)(Path("example.mp4"), 67, "Question").details
        logs = details["event_log"]
        self.assertEqual(logs[1]["interpretation"], "purpose of button press unclear")
        revision = next(entry for entry in logs if entry["kind"] == "resolution")
        self.assertEqual(revision["related_ids"], ["T1"])
        self.assertEqual(revision["observed_at"], [40, 40])
        self.assertEqual(revision["written_at"], 67)
        self.assertIn("started the timed trial", revision["interpretation"])

    def test_exact_label_retrieves_entity_ahead_of_more_similar_text(self):
        backend = ScriptedBackend(
            [(4.0, 5.0), (65.0,)],
            [
                extraction(observation(1, "object", "serial number X17 on a defibrillator", 1, ["X17"]),
                           observation(2, "object", "white inspection alert blinking by the meter", 2)),
                proposal(links={"o1": {"target": "new"}, "o2": {"target": "new"}}),
                extraction(observation(1, "object", "white inspection alert blinking by the meter", 1, ["X17"])),
                proposal(links={"o1": {"target": "E1", "history": ["L1"]}}),
                "A",
            ],
        )
        details = memory.ContinuousMemory(backend, history_top_k=1)(
            Path("example.mp4"), 66, "Question"
        ).details
        self.assertEqual(details["segments"][1]["retrieved_log_ids"], ["L1"])
        self.assertEqual(details["event_log"][-1]["related_ids"], ["E1"])

    def test_pending_entity_cannot_replace_a_confirmed_task_relation(self):
        pending_link = {"o1": {"target": "pending", "clue": "Read the label"}}
        backend = ScriptedBackend(
            [(3.0,), (65.0,)],
            [
                extraction(observation(1, "object", "sample R7", 1, ["R7"])),
                proposal(links={"o1": {"target": "new"}},
                         updates=[{"target": "t1", "observations": ["o1"],
                                   "set": {"goal": "Measure sample R7", "related": ["o1"]}}]),
                extraction(observation(1, "object", "sample label out of view", 1)),
                proposal(links=pending_link, updates=[
                    {"target": "T1", "observations": ["o1"], "set": {"related": ["o1"]}},
                ]),
                proposal(links=pending_link),
                "A",
            ],
        )
        details = memory.ContinuousMemory(backend)(Path("example.mp4"), 66, "Question").details
        self.assertEqual(details["state_table"]["T1"]["fields"]["related"]["value"], ["E1"])
        self.assertIn("pending", details["event_log"][-1])


if __name__ == "__main__":
    unittest.main()
