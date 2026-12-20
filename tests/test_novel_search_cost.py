"""Tests for the drive-free mirror pre-check in ``generate_novel``.

What is being proved, against the live brain (seed 42; every
case below was probe-measured on fresh equivalent brains
before shipping, comparing the real driving DFS against a
pure graph mirror run over the same attested transitions):

- disjoint taught lines (no shared bridge token) and an
  exhausted seed (both crossings already stored as own
  speech) refuse ``no_novel_crossing`` driving *nothing*:
  pool drive calls/spikes unchanged, ``candidates_tried`` and
  ``total_drive_spikes`` zero, ``steps`` empty -- while the
  refusal reason, deepest ``tokens`` and ``sources`` are
  exactly what the driving search returned. Probe savings per
  call: disjoint "the" 9 calls / 2457 spikes / 0.848s,
  disjoint "zebra" 5 / 1466 / 0.500s, exhausted "the" and "a"
  13 / 3053 / ~3.2-3.3s each (mirror itself ~0.0001s);
- crossing-exists states (distinct and shared starts) still
  run the driving search unchanged: same chosen line,
  ``novel=True``, crossing evidence, 3 validated steps and
  ``total_drive_spikes`` reconciling with the pool delta;
- bound refusals still drive with their previous evidence:
  ``max_tokens=2`` refuses ``max_tokens`` carrying the
  partial path, ``node_budget=1`` refuses ``node_budget``;
- ``unknown_start`` / ``too_few_sources`` still drive nothing
  (pre-check sits after those checks, unchanged).

The mirror only shortcuts when it exhausts clean (no
acceptance-shaped node, no depth-bound node, no budget
breach); its node set is a superset of the driving search's
pruned subset, so a clean mirror exhaust proves the driving
search must refuse ``no_novel_crossing`` with the same
reason. Honest boundary unchanged: attested last-token
transitions supply word order and the crossing; sequential/
bag drive use per-token pool codes -- not grammar or
semantics. Threshold 0.35 and bounds unchanged.
"""

import unittest

from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMP = "the compass shows north"
ACOMP = "a compass shows north"
TEL_NORTH = "the telescope shows north"
A_RINGS = "a compass shows rings"
ZEBRA = "zebra stripes glow"


def _taught(lines, own=()):
    tb = TalkableBrain(seed=42)
    for line in lines:
        tb.hear(line)
    for line in own:
        tb.hear(line, speaker=tb.name)
    return tb


class TestNovelSearchCost(unittest.TestCase):

    def test_disjoint_refuses_driving_nothing(self):
        tb = _taught([TEL, ZEBRA])
        pool = tb.memory.pool
        calls, spikes = pool.drive_calls, pool.drive_spikes_total
        result = tb.generate_novel("the")
        self.assertEqual(result["mode"], "no_novel_generation")
        self.assertEqual(result["reason"], "no_novel_crossing")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["novel"])
        self.assertEqual(result["tokens"], TEL.split())
        self.assertEqual(result["sources"], [TEL])
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["candidates_tried"], 0)
        self.assertEqual(result["total_drive_spikes"], 0)
        self.assertEqual(result["substrate"]["total_drive_spikes"], 0)
        self.assertEqual(result["nodes_expanded"], 4)
        self.assertEqual(pool.drive_calls, calls)
        self.assertEqual(pool.drive_spikes_total, spikes)

        calls, spikes = pool.drive_calls, pool.drive_spikes_total
        result = tb.generate_novel("zebra")
        self.assertEqual(result["reason"], "no_novel_crossing")
        self.assertEqual(result["tokens"], ZEBRA.split())
        self.assertEqual(result["sources"], [ZEBRA])
        self.assertEqual(result["total_drive_spikes"], 0)
        self.assertEqual(pool.drive_calls, calls)
        self.assertEqual(pool.drive_spikes_total, spikes)

    def test_exhausted_seed_refuses_driving_nothing(self):
        # Both crossings from these seeds already stored as own
        # speech: graph paths exist but none is novel, so the
        # mirror exhausts clean for both starts.
        tb = _taught([TEL, ACOMP], own=(TEL_NORTH, A_RINGS))
        pool = tb.memory.pool
        for start, tokens, sources in (
                ("the", TEL_NORTH.split(), [TEL, ACOMP]),
                ("a", A_RINGS.split(), [ACOMP, TEL])):
            calls = pool.drive_calls
            spikes = pool.drive_spikes_total
            result = tb.generate_novel(start)
            self.assertEqual(result["mode"], "no_novel_generation")
            self.assertEqual(result["reason"], "no_novel_crossing")
            self.assertEqual(result["tokens"], tokens)
            self.assertEqual(result["sources"], sources)
            self.assertEqual(result["steps"], [])
            self.assertEqual(result["candidates_tried"], 0)
            self.assertEqual(result["total_drive_spikes"], 0)
            self.assertEqual(result["nodes_expanded"], 5)
            self.assertEqual(pool.drive_calls, calls)
            self.assertEqual(pool.drive_spikes_total, spikes)

    def test_crossing_states_still_drive_and_succeed(self):
        shared = _taught([TEL, COMP])
        pool = shared.memory.pool
        spikes = pool.drive_spikes_total
        result = shared.generate_novel("the")
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertTrue(result["novel"])
        self.assertEqual(result["crossing"]["bridge_token"], "shows")
        self.assertEqual(len(result["steps"]), 3)
        self.assertGreater(result["candidates_tried"], 0)
        self.assertGreater(result["total_drive_spikes"], 0)
        self.assertEqual(pool.drive_spikes_total - spikes,
                         result["total_drive_spikes"])

        distinct = _taught([TEL, ACOMP])
        result = distinct.generate_novel("a")
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["text"], A_RINGS)
        self.assertTrue(result["novel"])
        self.assertEqual(len(result["steps"]), 3)

    def test_bound_and_budget_refusals_still_drive(self):
        tb = _taught([TEL, COMP])
        pool = tb.memory.pool
        spikes = pool.drive_spikes_total
        bounded = tb.generate_novel("the", max_tokens=2)
        self.assertEqual(bounded["reason"], "max_tokens")
        self.assertEqual(bounded["tokens"], ["the", "telescope"])
        self.assertEqual(len(bounded["steps"]), 1)
        self.assertGreater(bounded["total_drive_spikes"], 0)
        self.assertEqual(pool.drive_spikes_total - spikes,
                         bounded["total_drive_spikes"])

        spikes = pool.drive_spikes_total
        budget = tb.generate_novel("the", node_budget=1)
        self.assertEqual(budget["reason"], "node_budget")
        self.assertGreater(budget["total_drive_spikes"], 0)
        self.assertEqual(pool.drive_spikes_total - spikes,
                         budget["total_drive_spikes"])

    def test_unknown_and_too_few_still_drive_nothing(self):
        tb = _taught([TEL, ACOMP])
        pool = tb.memory.pool
        calls = pool.drive_calls
        result = tb.generate_novel("qxzvblorp")
        self.assertEqual(result["reason"], "unknown_start")
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["candidates_tried"], 0)
        self.assertEqual(pool.drive_calls, calls)

        one = _taught([TEL])
        calls = one.memory.pool.drive_calls
        result = one.generate_novel("the")
        self.assertEqual(result["reason"], "too_few_sources")
        self.assertEqual(one.memory.pool.drive_calls, calls)


if __name__ == "__main__":
    unittest.main()
