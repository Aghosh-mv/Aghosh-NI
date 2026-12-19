"""Load tests for background consolidation at larger-than-demo sizes.

The versioned-memory tests (tests/test_versioned_memory.py) prove the
mechanism at 1-2 experiences. These tests repeat the same invariants
at bounded larger sizes (12-20 experiences, one small TalkableBrain),
where the unified-network snapshot is a real deepcopy of a grown
network:

- snapshot swap reconciles versions and forgets nothing: first/mid/
  last memories and every tail experience logged after the snapshot
  are recallable after the swap, a stranger cues nothing;
- sleep (live ``consolidate(force=True)``) and background snapshot
  consolidation agree on the counts that matter (replayed patterns,
  hippocampus consolidations, drive spikes) on identical memories;
- a failing consolidation at scale drops the snapshot, applies
  nothing, and leaves the live memory serving and logging;
- a slow (gated) background consolidator serves live recall while
  running, swaps only between turns, and replays the tail logged
  in the meantime with no experience lost;
- through TalkableBrain, a real background swap keeps prompt
  hygiene: respond() prompts stay out of the fragment sources
  (``fragment_source=False``) while recall and stranger refusal
  behave as before.

Measured costs live in examples/background_load.py and the README
section on consolidation at larger sizes. These tests assert
correctness invariants only -- no timing assertions, because wall
clock on a shared machine proves nothing.
"""

import threading
import unittest

from ni.conversation import TalkableBrain
from ni.memory.system import MemorySystem
from ni.memory.versioned import (
    BackgroundConsolidator,
    apply_snapshot,
    consolidate_snapshot,
    make_snapshot,
)

TEL = "the telescope shows rings"
COMPASS = "the compass shows north"


def _contents(memories):
    return [m.content for m in memories]


def _fill(ms, n, prefix="item"):
    for i in range(n):
        ms.experience(
            {"item": f"{prefix}{i}", "position": i, "group": f"g{i % 10}"},
            emotional_weight=0.9,
        )


def _recalled(ms, item):
    return any(
        h.get("item") == item
        for h in _contents(ms.recall_from_cue({"item": item}))
    )


class TestBackgroundLoad(unittest.TestCase):
    def test_snapshot_swap_at_scale_forgets_nothing(self):
        ms = MemorySystem()
        _fill(ms, 15)
        snap = make_snapshot(ms)
        for j in range(3):
            ms.experience({"item": f"tail{j}", "position": 1000 + j},
                          emotional_weight=0.9)
        consolidate_snapshot(snap)
        result = apply_snapshot(ms, snap)
        self.assertEqual(result["replayed_tail"], 3)
        self.assertEqual(
            ms.memory_versions(),
            {"logged": 18, "consolidated_up_to": 15, "pending": 3},
        )
        for item in ("item0", "item7", "item14", "tail0", "tail1", "tail2"):
            self.assertTrue(_recalled(ms, item), item)
        self.assertEqual(_contents(ms.recall_from_cue({"item": "zzzznotpresent"})), [])

    def test_sleep_background_parity_counts(self):
        def build():
            ms = MemorySystem()
            _fill(ms, 12)
            return ms

        live = build().consolidate(force=True)
        snap_stats = consolidate_snapshot(make_snapshot(build()))
        self.assertEqual(live["pool"]["replayed"], snap_stats["pool"]["replayed"])
        self.assertEqual(
            live["hippocampus_consolidated"],
            snap_stats["hippocampus_consolidated"],
        )
        self.assertEqual(live["pool"]["drive_spikes"], snap_stats["pool"]["drive_spikes"])

    def test_failure_at_scale_keeps_serving(self):
        def boom(snapshot):
            raise RuntimeError("probe-boom")

        ms = MemorySystem()
        _fill(ms, 20)
        bg = BackgroundConsolidator(ms, consolidate_fn=boom)
        self.assertTrue(bg.run_once()["started"])
        poll = bg.poll()
        self.assertFalse(poll["applied"])
        self.assertEqual(poll["reason"], "failed")
        self.assertEqual(bg.applied_count, 0)
        # Nothing applied, nothing lost: still serving, still logging.
        self.assertTrue(_recalled(ms, "item7"))
        self.assertEqual(
            ms.memory_versions(),
            {"logged": 20, "consolidated_up_to": 0, "pending": 20},
        )
        ms.experience({"item": "afterfailure", "position": 99},
                      emotional_weight=0.9)
        self.assertEqual(ms.memory_versions()["logged"], 21)
        self.assertTrue(_recalled(ms, "afterfailure"))

    def test_slow_consolidation_tail_replay_at_scale(self):
        gate = threading.Event()

        def slow(snapshot):
            gate.wait(30)
            return consolidate_snapshot(snapshot)

        ms = MemorySystem()
        _fill(ms, 15)
        bg = BackgroundConsolidator(ms, consolidate_fn=slow)
        self.assertTrue(bg.request())
        self.assertEqual(bg.poll()["reason"], "running")
        self.assertTrue(_recalled(ms, "item3"))
        for j in range(2):
            ms.experience({"item": f"during{j}", "position": 2000 + j},
                          emotional_weight=0.9)
        gate.set()
        self.assertTrue(bg.wait(60))
        poll = bg.poll()
        self.assertTrue(poll["applied"])
        self.assertEqual(poll["replayed_tail"], 2)
        self.assertTrue(_recalled(ms, "during0"))
        self.assertTrue(_recalled(ms, "during1"))
        self.assertTrue(_recalled(ms, "item14"))
        self.assertEqual(
            ms.memory_versions(),
            {"logged": 17, "consolidated_up_to": 15, "pending": 2},
        )

    def test_talkable_background_swap_keeps_prompt_hygiene(self):
        tb = TalkableBrain(seed=42)
        tb.hear(TEL)
        tb.hear(COMPASS)
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(timeout=120))
        reply = tb.respond("telescope")  # between-turns poll applies the swap
        self.assertEqual(reply["mode"], "recall")
        self.assertEqual(reply["text"], TEL)
        self.assertGreaterEqual(tb.background_status()["applied_count"], 1)
        # The respond() prompt is stored but flagged out of fragment sources.
        prompt_mains = [
            m for m in tb.memory.hippocampus.memories.values()
            if m.content.get("kind") == "chat"
            and m.content.get("text") == "telescope"
        ]
        self.assertTrue(prompt_mains)
        self.assertIs(prompt_mains[0].content.get("fragment_source"), False)
        sources = [text for text, _ in tb._composition_sources()]
        self.assertEqual(sources[:2], [TEL, COMPASS])
        self.assertNotIn("telescope", sources)
        # Strangers still get no fake recall after the swap.
        stranger = tb.respond("qxzvblorp")
        self.assertNotEqual(stranger["mode"], "recall")
        self.assertNotEqual(stranger["text"], TEL)


if __name__ == "__main__":
    unittest.main()
