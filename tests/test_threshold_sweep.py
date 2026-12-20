"""Pins for the completion-threshold sweep (default 0.35 unchanged).

A probe-first sweep over completion_threshold in
{0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.45, 0.55, 0.7, 0.85, 1.0, 1.01}
on canonical fresh brains (distinct-start and shared-start teach
sets, disjoint lines, stranger/false cues, after sleep,
exhausted-seed states, and own-speech-blocked respond() states)
measured:

- every canonical true substrate overlap on the surfaces swept
  here is exactly 1.0, except one predict_next step on the
  disjoint zebra line at 0.983333 (the pair-scored line-start
  step under the scoped start-pair gate, 0.16.0; token-scored
  step measured 0.978261 before it)
  (``predict_next("zebra stripes")`` -> "glow") -- pair-coded
  sequential steps shipped later measure a 0.95082 true minimum
  on the distinct-start correct line, still far above 0.35;
- invented-token evidence overlaps are 0.0 (a token with no
  stored token-link pattern); wrong-order attested tokens
  overlap 1.0 only at the token-scored first step and 0.0 at
  every pair-coded step after it, since pair-coded storage
  shipped after this sweep (see
  tests/test_order_sensitivity.py) -- attested transitions
  still supply which tokens may follow what;
- pool partial-cue raw scores are 1.0 for true cues and 0.0 for
  a stranger cue at every threshold (the stranger is stopped by
  the min_cue_overlap guard / no eligible entry, not by the
  completion threshold);
- chosen lines, refusal reasons and evidence verdicts are
  identical for every threshold in (0, 0.983333]: the first
  flips appear only above the measured true minimum (above
  0.983333 for the zebra step, above 1.0 everywhere else), and
  at threshold 0.0 a zero-overlap invented step would validate
  (0.0 >= 0.0), so 0.0 is outside the separating plateau.

0.35 therefore sits strictly inside the measured separating
plateau -- at least 0.35 above the false maximum (0.0) and at
least 0.633 below the true minimum (0.983333) -- and is not on
a failure boundary for any canonical proven behaviour. No
default change was justified; these tests pin the measured
margins and flip points so a future threshold change must
confront them. Thresholds are exercised by mutating
``pool.completion_threshold`` (the attribute every surface
reads dynamically) and restoring it afterwards, the pattern
existing substrate tests already use.

Honest boundary unchanged: attested-transition recombination
with pair-coded sequential steps after the first (the bag gate
remains per-token), not grammar or semantics; drives
and other pool parameters remain hand-tuned.
"""

import unittest

from ni.conversation import TalkableBrain
from ni.memory.pool import PoolMemory

TEL = "the telescope shows rings"
COMP_THE = "the compass shows north"
ACOMP = "a compass shows north"
ZEBRA = "zebra stripes glow"
TEL_NORTH = "the telescope shows north"
A_RINGS = "a compass shows rings"


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _at(tb, threshold, fn):
    """Run fn with pool.completion_threshold set, then restore."""
    pool = tb.memory.pool
    saved = pool.completion_threshold
    pool.completion_threshold = threshold
    try:
        return fn()
    finally:
        pool.completion_threshold = saved


def _all_overlaps(result):
    vals = []

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "overlap":
                    vals.append(v)
                elif k == "token_overlaps":
                    vals.extend(v.values())
                else:
                    walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(result)
    return vals


class TestThresholdPlateau(unittest.TestCase):
    """Canonical verdicts are identical across the plateau."""

    def test_default_is_035_and_evidence_reports_it(self):
        tb = _taught([TEL, COMP_THE])
        self.assertEqual(tb.memory.pool.completion_threshold, 0.35)
        result = tb.generate_novel()
        self.assertEqual(result["substrate"]["threshold"], 0.35)
        for step in result["steps"]:
            self.assertEqual(step["substrate"]["threshold"], 0.35)

    def test_canonical_lines_identical_across_plateau(self):
        tb = _taught([TEL, COMP_THE])
        for thr in (0.1, 0.35, 0.9):
            novel = _at(tb, thr, lambda: tb.generate_novel())
            self.assertEqual(novel["text"], TEL_NORTH, f"thr={thr}")
            self.assertTrue(novel["novel"])
            composed = _at(tb, thr, lambda: tb.compose())
            self.assertEqual(composed["text"], TEL_NORTH, f"thr={thr}")
            pred = _at(
                tb, thr,
                lambda: tb.predict_next("the telescope shows"))
            self.assertEqual(pred["token"], "rings", f"thr={thr}")
            gen = _at(tb, thr, lambda: tb.generate())
            self.assertEqual(gen["text"], TEL, f"thr={thr}")

        tb = _taught([TEL, ACOMP])
        for thr in (0.1, 0.35, 0.9):
            novel = _at(tb, thr, lambda: tb.generate_novel("a"))
            self.assertEqual(novel["text"], A_RINGS, f"thr={thr}")

    def test_true_overlaps_are_one_except_zebra_step(self):
        tb = _taught([TEL, COMP_THE])
        novel = tb.generate_novel()
        self.assertEqual(set(_all_overlaps(novel)), {1.0})

        dis = _taught([TEL, ZEBRA])
        pred = dis.predict_next("zebra stripes")
        self.assertEqual(pred["token"], "glow")
        overlaps = [s["overlap"] for s in pred["substrate"]["steps"]]
        # The one fractional true margin measured in the sweep:
        # steps are zebra, stripes, glow in order. Scoped
        # start-pair gate (0.16.0): zebra is an attested line
        # start, so step 0 is pair-scored at 0.983333 (was the
        # token-scored 0.978261); the margin is unchanged in kind.
        self.assertEqual(min(overlaps), 0.983333)
        self.assertIn(1.0, overlaps)


class TestThresholdFlips(unittest.TestCase):
    """Verdicts flip only above the measured true minimum."""

    def test_zebra_prediction_flips_above_its_margin(self):
        dis = _taught([TEL, ZEBRA])
        ok = _at(dis, 0.9, lambda: dis.predict_next("zebra stripes"))
        self.assertEqual(ok["token"], "glow")
        refused = _at(dis, 0.99,
                      lambda: dis.predict_next("zebra stripes"))
        self.assertEqual(refused["mode"], "no_prediction")
        self.assertEqual(refused["reason"],
                         "no_substrate_validated_candidate")

    def test_above_one_every_substrate_surface_refuses(self):
        tb = _taught([TEL, COMP_THE])

        def at_101(fn):
            return _at(tb, 1.01, fn)

        self.assertEqual(at_101(lambda: tb.generate_novel())["reason"],
                         "no_novel_crossing")
        self.assertEqual(at_101(lambda: tb.compose())["mode"],
                         "no_composition")
        self.assertEqual(
            at_101(lambda: tb.predict_next("the telescope shows"))["reason"],
            "no_substrate_validated_candidate")
        self.assertEqual(at_101(lambda: tb.generate())["mode"],
                         "no_generation")
        # The overlaps themselves do not move with the threshold:
        # the refusal is the comparison, not different evidence.
        novel = at_101(lambda: tb.generate_novel())
        self.assertEqual(novel["candidates_tried"], 2)

    def test_pool_true_score_one_stranger_zero_at_every_threshold(self):
        pool = PoolMemory(pool_size=512)
        pool.store("m1", {"item": "beta", "position": 1},
                   emotional_weight=0.9)
        for thr in (0.0, 0.35, 1.0):
            saved = pool.completion_threshold
            pool.completion_threshold = thr
            try:
                entry, score, _ = pool.complete({"item": "beta"})
                self.assertIsNotNone(entry, f"thr={thr}")
                self.assertEqual(score, 1.0)
                entry, score, _ = pool.complete({"item": "qqqv"})
                self.assertIsNone(entry, f"thr={thr}")
                self.assertEqual(score, 0.0)
            finally:
                pool.completion_threshold = saved
        # Above the true score the same 1.0 raw overlap refuses.
        saved = pool.completion_threshold
        pool.completion_threshold = 1.01
        try:
            entry, score, _ = pool.complete({"item": "beta"})
            self.assertIsNone(entry)
            self.assertEqual(score, 1.0)
        finally:
            pool.completion_threshold = saved


class TestThresholdFalseSide(unittest.TestCase):
    """The false maximum is 0.0; threshold 0.0 would erase it."""

    def test_invented_token_overlap_zero_and_validates_only_at_zero(self):
        tb = _taught([TEL, COMP_THE])
        seq = tb._sequential_substrate_evidence(["zebra", "shows"])
        self.assertEqual([s["overlap"] for s in seq["steps"]],
                         [0.0, 0.0])
        self.assertFalse(seq["validated"])  # at the 0.35 default

        at_zero = _at(
            tb, 0.0,
            lambda: tb._sequential_substrate_evidence(
                ["zebra", "shows"]))
        # 0.0 >= 0.0: a zero-overlap step validates at threshold
        # zero, which is exactly why 0.0 is outside the plateau.
        self.assertTrue(at_zero["validated"])

        bag = tb._substrate_evidence(["the", "qqqv", "shows"])
        self.assertEqual(bag["token_overlaps"]["qqqv"], 0.0)
        self.assertFalse(bag["validated"])

    def test_wrong_order_attested_tokens_fail_pair_steps(self):
        # Pair-coded steps judge adjacency: the token-scored
        # first step still completes, every later wrong-order
        # step scores 0.0. Pinned so the threshold is never
        # credited with grammar -- pair patterns attest
        # adjacency only.
        tb = _taught([TEL, COMP_THE])
        seq = tb._sequential_substrate_evidence(
            ["north", "shows", "the"])
        self.assertEqual([s["overlap"] for s in seq["steps"]],
                         [1.0, 0.0, 0.0])
        self.assertFalse(seq["validated"])


if __name__ == "__main__":
    unittest.main()
