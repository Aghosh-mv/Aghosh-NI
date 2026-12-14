"""Tests for versioned background consolidation (ni/memory/versioned.py).

What is being proved, against the live MemorySystem:

- every experience is logged immediately and ``memory_versions()``
  reports logged / consolidated_up_to / pending truthfully;
- a snapshot is a deep copy: consolidating (or mangling) it never
  touches the live memory that keeps serving chat;
- applying a snapshot replays the tail logged after the snapshot, so
  a turn taken while consolidation ran is still recallable;
- a failing consolidation drops the snapshot, keeps the live memory
  serving, and records the error -- a partial snapshot never applies;
- a slow background consolidator never blocks serving: ``poll()``
  reports "running" and only swaps between turns, once finished.
"""

import threading
import unittest

from ni.memory.system import MemorySystem
from ni.memory.versioned import (
    BackgroundConsolidator,
    apply_snapshot,
    consolidate_snapshot,
    make_snapshot,
)


def _contents(memories):
    return [m.content for m in memories]


class TestExperienceLog(unittest.TestCase):
    def test_experience_is_logged_immediately(self):
        ms = MemorySystem()
        ms.experience({"item": "alpha", "position": 0}, emotional_weight=0.9)
        ms.experience({"item": "beta", "position": 1}, emotional_weight=0.9)
        self.assertEqual(
            ms.memory_versions(),
            {"logged": 2, "consolidated_up_to": 0, "pending": 2},
        )
        self.assertEqual(ms.get_stats()["versions"], ms.memory_versions())

    def test_log_records_even_below_encoding_threshold(self):
        # The log is the record of what happened while a snapshot was
        # being made; encoding thresholds decide storage, not logging.
        ms = MemorySystem()
        ms.experience({"item": "faint"}, emotional_weight=0.1)
        self.assertEqual(ms.memory_versions()["logged"], 1)
        self.assertEqual(len(ms.experience_log), 1)


class TestSnapshotIsolation(unittest.TestCase):
    def test_snapshot_is_deep_copy_of_live(self):
        ms = MemorySystem()
        ms.experience({"item": "alpha", "position": 0}, emotional_weight=0.9)
        snap = make_snapshot(ms)
        self.assertEqual(snap.log_len, 1)
        self.assertEqual(len(snap.hippocampus.memories),
                         len(ms.hippocampus.memories))
        # Mangling the snapshot must not touch the live memory.
        snap.hippocampus.memories.clear()
        snap.pool.patterns.clear()
        self.assertEqual(len(ms.hippocampus.memories), 1)
        self.assertTrue(ms.pool.patterns)

    def test_consolidating_snapshot_leaves_live_untouched(self):
        ms = MemorySystem()
        ms.experience({"item": "alpha", "position": 0}, emotional_weight=0.9)
        live_before = len(ms.hippocampus.memories)
        live_pool_before = ms.pool.get_stats()["replay_strengthenings"]
        snap = make_snapshot(ms)
        stats = consolidate_snapshot(snap)
        self.assertIn("transferred_to_neocortex", stats)
        self.assertEqual(len(ms.hippocampus.memories), live_before)
        # Consolidation (pool replay strengthening) happened only
        # inside the snapshot; the live pool is untouched.
        self.assertGreater(
            snap.pool.get_stats()["replay_strengthenings"], 0)
        self.assertEqual(
            ms.pool.get_stats()["replay_strengthenings"], live_pool_before)


class TestApplySnapshot(unittest.TestCase):
    def test_apply_replays_tail_logged_after_snapshot(self):
        ms = MemorySystem()
        ms.experience({"item": "alpha", "position": 0}, emotional_weight=0.9)
        snap = make_snapshot(ms)  # base_version = 1
        # A "turn" taken while consolidation runs on the snapshot.
        ms.experience({"item": "telescope", "position": 9},
                      emotional_weight=0.9)
        result = apply_snapshot(ms, snap)
        self.assertEqual(result["base_version"], 1)
        self.assertEqual(result["replayed_tail"], 1)
        # Tail experience survived the swap; snapshot content too.
        self.assertIn({"item": "telescope", "position": 9},
                      _contents(ms.recall_from_cue({"item": "telescope"})))
        self.assertIn({"item": "alpha", "position": 0},
                      _contents(ms.recall_from_cue({"item": "alpha"})))
        versions = ms.memory_versions()
        self.assertEqual(versions["consolidated_up_to"], 1)
        self.assertEqual(versions["logged"], 2)
        self.assertEqual(versions["pending"], 1)

    def test_refusing_to_apply_failed_snapshot(self):
        ms = MemorySystem()
        ms.experience({"item": "alpha"}, emotional_weight=0.9)
        snap = make_snapshot(ms)
        snap.error = "RuntimeError: boom"
        with self.assertRaises(ValueError):
            apply_snapshot(ms, snap)


class TestBackgroundConsolidator(unittest.TestCase):
    def test_failed_consolidation_keeps_live_serving(self):
        def boom(snapshot):
            raise RuntimeError("boom-test")

        ms = MemorySystem()
        ms.experience({"item": "alpha", "position": 0}, emotional_weight=0.9)
        bg = BackgroundConsolidator(ms, consolidate_fn=boom)
        self.assertTrue(bg.run_once()["started"])
        poll = bg.poll()
        self.assertFalse(poll["applied"])
        self.assertEqual(poll["reason"], "failed")
        self.assertIn("boom-test", poll["error"])
        self.assertIn("boom-test", bg.last_error)
        self.assertEqual(bg.applied_count, 0)
        # Live memory untouched and still recallable.
        self.assertIn({"item": "alpha", "position": 0},
                      _contents(ms.recall_from_cue({"item": "alpha"})))
        self.assertEqual(ms.memory_versions()["consolidated_up_to"], 0)

    def test_slow_consolidation_serves_live_and_swaps_between_turns(self):
        gate = threading.Event()

        def slow(snapshot):
            gate.wait(10)
            return consolidate_snapshot(snapshot)

        ms = MemorySystem()
        ms.experience({"item": "alpha", "position": 0}, emotional_weight=0.9)
        bg = BackgroundConsolidator(ms, consolidate_fn=slow)
        self.assertTrue(bg.request())
        self.assertTrue(bg.busy)
        # A second request while busy is a no-op, not a queue.
        self.assertFalse(bg.request())
        # Between-turns poll while running: nothing swaps, serving goes on.
        self.assertEqual(bg.poll()["reason"], "running")
        # A turn taken during consolidation is served from live memory.
        ms.experience({"item": "beta", "position": 1}, emotional_weight=0.9)
        self.assertIn({"item": "beta", "position": 1},
                      _contents(ms.recall_from_cue({"item": "beta"})))
        gate.set()
        self.assertTrue(bg.wait(10))
        poll = bg.poll()
        self.assertTrue(poll["applied"])
        self.assertEqual(poll["replayed_tail"], 1)
        # After the swap both the snapshot content and the tail survive.
        self.assertIn({"item": "beta", "position": 1},
                      _contents(ms.recall_from_cue({"item": "beta"})))
        self.assertIn({"item": "alpha", "position": 0},
                      _contents(ms.recall_from_cue({"item": "alpha"})))

    def test_idle_poll_is_harmless(self):
        ms = MemorySystem()
        bg = BackgroundConsolidator(ms)
        self.assertEqual(bg.poll()["reason"], "idle")
        self.assertTrue(bg.wait(1))


if __name__ == "__main__":
    unittest.main()
