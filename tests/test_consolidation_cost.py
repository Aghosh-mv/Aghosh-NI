"""Consolidation-cost pins after pair-coded storage (PR #24 chunk).

Probe measured, with pair storage live, at bounded sizes
(2/4/6/8 taught 4-token lines, TalkableBrain seed 42, 1-CPU box):
snapshot deepcopy stayed comparatively cheap while consolidate
(hippocampal replay over snapshot patterns) and the swap tail
replay grew superlinearly. Correctness held at every measured
size: first/mid/last and both tail lines recall by one-token cue,
a stranger token completes nothing.

The one shipped code cut is identical-output: PoolMemory.consolidate
used to compute a 50%-subsample completion via _propagate and then
discard it (`completed` was never read; strengthening always used
the full original pattern). _propagate is pure read-only scoring
over synapse weights -- it does not step the network, move weights,
or touch drive counters -- so deleting the dead computation cannot
change any output. Proven in-task by a full-state fingerprint
(canonicalised synapse/neuron/pattern/entry/complete hashes over
the n=4 scenario) identical before and after the cut, plus demo
and suite runs. These tests pin the recorded counts so a future
change that alters consolidation arithmetic fails loudly instead
of quietly.
"""

import unittest

from ni.conversation import TalkableBrain
from ni.memory.pool import PoolMemory
from ni.memory.versioned import (
    apply_snapshot,
    consolidate_snapshot,
    make_snapshot,
)


def _line(i, prefix="alpha"):
    return f"{prefix}{i} beta{i} gamma{i} delta{i}"


def _teach(tb, n, prefix="alpha"):
    lines = [_line(i, prefix) for i in range(n)]
    for ln in lines:
        tb.hear(ln)
    return lines


class TestConsolidationCost(unittest.TestCase):
    def test_counts_pinned_to_pre_cut_probe(self):
        # Recorded pre-cut probe values for n=2 (seed 42): 18 patterns
        # (2 lines x main + 4 token-links + 4 pair-links), replayed 18,
        # strengthenings 49516, consolidate drive spikes 5365, pruned 0.
        tb = TalkableBrain(seed=42)
        _teach(tb, 2)
        stats = consolidate_snapshot(make_snapshot(tb.memory))["pool"]
        self.assertEqual(stats["replayed"], 18)
        self.assertEqual(stats["strengthenings"], 49516)
        self.assertEqual(stats["drive_spikes"], 5365)
        self.assertEqual(stats["pruned_weights"], 0)

    def test_consolidate_no_longer_calls_propagate(self):
        # The dead subsample completion is gone: consolidation must
        # succeed with identical counts even if _propagate is broken.
        tb = TalkableBrain(seed=42)
        _teach(tb, 2)
        snap = make_snapshot(tb.memory)
        original = PoolMemory._propagate

        def boom(self, active, steps=None):
            raise AssertionError("consolidate called _propagate")

        PoolMemory._propagate = boom
        try:
            stats = consolidate_snapshot(snap)["pool"]
        finally:
            PoolMemory._propagate = original
        self.assertEqual(stats["replayed"], 18)
        self.assertEqual(stats["strengthenings"], 49516)
        self.assertEqual(stats["drive_spikes"], 5365)

    def test_snapshot_swap_counts_and_recall_with_pair_tail(self):
        tb = TalkableBrain(seed=42)
        lines = _teach(tb, 2)
        snap = make_snapshot(tb.memory)
        tails = _teach(tb, 2, prefix="tail")
        stats = consolidate_snapshot(snap)["pool"]
        self.assertEqual(stats["replayed"], 18)
        applied = apply_snapshot(tb.memory, snap)
        # Each heard tail line logs 9 experiences under pair storage.
        self.assertEqual(applied["replayed_tail"], 18)
        self.assertEqual(
            tb.memory.memory_versions(),
            {"logged": 36, "consolidated_up_to": 18, "pending": 18},
        )
        pool = tb.memory.pool
        for ln in (lines[0], lines[1], tails[0], tails[1]):
            entry, _score, _completed = pool.complete({"token": ln.split()[0]})
            self.assertIsNotNone(entry, ln)
            self.assertEqual(entry.content.get("text"), ln)
        stranger, _score, _completed = pool.complete({"token": "qqqv"})
        self.assertIsNone(stranger)

    def test_thresholds_unchanged(self):
        pool = TalkableBrain(seed=42).memory.pool
        self.assertEqual(pool.completion_threshold, 0.35)
        self.assertEqual(pool.min_cue_overlap, 0.25)
        self.assertEqual(pool.propagation_threshold, 0.12)


if __name__ == "__main__":
    unittest.main()
