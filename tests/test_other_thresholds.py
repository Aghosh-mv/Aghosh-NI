"""Pins for the other-thresholds sweep (defaults 0.25 / 0.12 unchanged).

Probe-first sweep (recorded in the PR for this change) over
min_cue_overlap in {0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.333333,
0.34, 0.4, 0.5, 0.51, 0.75, 1.0, 1.01} and propagation_threshold in
{0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.16, 0.2, 0.24, 0.28, 0.3,
0.32, 0.34, 0.4, 0.5, 0.65, 1.0, 1.01}, on canonical fresh brains
(distinct-start, shared-start and disjoint teach sets, stranger
cues, after sleep, and own-speech-blocked states), measuring pool
complete() scores, token-cue ratios, sequential/bag substrate
overlaps, chosen lines and refusals, plus fresh respond()/say()
probes at boundary values. (Exhausted-seed novel-search states are
covered by the PR #17 mirror semantics, unchanged here.)

Measured margins:

- min_cue_overlap (the pool complete() stranger guard, its only
  use): a true one-token cue covers 16/47 = 0.340425... of its
  token-link pattern in every canonical state probed (pair
  patterns shipped later are 60 units, so the same cue covers
  16/60 = 0.266667 of a pair pattern; complete() picks the best
  pattern, so the 0.340425... margin gating the guard is
  unchanged), while the
  best false ratio a stranger cue reaches over all patterns is
  0.042553... fresh (0.063829... in the own-speech-blocked probe
  state). Pool-complete verdicts are therefore identical for
  every threshold in (0.063829..., 0.340425...]; the default 0.25
  sits inside, at least 0.186 above the false maximum and
  0.090 below the true minimum. At 0.0 the guard is erased and a
  stranger cue falsely completes/recalls (score 0.717391 fresh).
  Above 0.340425... pool complete() itself refuses the true cue,
  but fresh _recall_by_tokens still answers via the hippocampal
  fallback, so the upper flip is masked at the chat surface
  fresh. Substrate-evidence surfaces (compose / generate_novel)
  do not read min_cue_overlap at all: identical at 1.01.
- propagation_threshold (only the _propagate score filter
  s >= propagation_threshold): canonical verdicts are identical
  for every threshold in [0.0, 0.34] across shared, distinct,
  disjoint and after-sleep probes; the default 0.12 sits inside
  that plateau. First flips under the pair-coded sequential
  cues shipped after this sweep: distinct-start predict_next
  between 0.65 and 0.8 before the scoped start-pair gate; under
  that gate the distinct-start prediction holds at 0.8 and 1.01
  (step-0 pair cue self-covers), and a probe holds even at
  propagation_threshold 1000.0 with degraded overlaps
  (the=0.5, telescope=0.516667, shows=0.52459, rings=0.516667 at
  >= 3.0, still >= 0.35); disjoint predict_next("zebra stripes")
  and shared-start predict/complete surfaces do not flip even
  at 1.01, because a pair cue's own units already cover at
  least 0.35 of its pair pattern with no propagation -- the
  composed respond() reply likewise holds at propagation 1.01
  and flips via completion_threshold 1.01 instead. No value strictly improves separation: invented
  tokens and the disjoint crossing token score 0.0 at every
  threshold, and false first-step propagation scores in fresh
  states (max 0.18-0.27) already exceed 0.12 -- top-k ranking by
  score, not this threshold alone, selects the true pattern's
  units (true minimum 0.42 fresh), with completion_threshold
  0.35 gating the completed overlap.

No default change was justified for either threshold; these tests
pin the measured margins and flip points. Thresholds are exercised
by mutating the pool attribute (read dynamically by every surface)
and restoring it afterwards, the pattern the completion-threshold
sweep tests already use.

Honest boundary unchanged: attested-transition recombination
with pair-coded sequential steps after the first (bag gate
per-token), not grammar or semantics; drives and other pool
parameters remain hand-tuned; the sequential substrate now
judges attested adjacency, not meaning (see
tests/test_order_sensitivity.py).
"""

import unittest

from ni.conversation import TalkableBrain
from ni.memory.pool import PoolMemory

TEL = "the telescope shows rings"
COMP_THE = "the compass shows north"
ACOMP = "a compass shows north"
ZEBRA = "zebra stripes glow"
TEL_NORTH = "the telescope shows north"


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _at(tb, attr, threshold, fn):
    """Run fn with a pool threshold attribute set, then restore."""
    pool = tb.memory.pool
    saved = getattr(pool, attr)
    setattr(pool, attr, threshold)
    try:
        return fn()
    finally:
        setattr(pool, attr, saved)


def _fresh_respond(lines, attr, threshold, utterance):
    tb = _taught(lines)
    setattr(tb.memory.pool, attr, threshold)
    return tb.respond(utterance)


class TestOtherThresholdDefaults(unittest.TestCase):
    def test_defaults_are_025_012_and_035(self):
        pool = PoolMemory(pool_size=512)
        self.assertEqual(pool.min_cue_overlap, 0.25)
        self.assertEqual(pool.propagation_threshold, 0.12)
        self.assertEqual(pool.completion_threshold, 0.35)


class TestMinCueMargin(unittest.TestCase):
    """The stranger guard's measured plateau is (false_max, true_min]."""

    def test_fresh_cue_ratios_pin_the_margins(self):
        tb = _taught([ACOMP, TEL])
        pool = tb.memory.pool
        true_cue = set(pool.encode({"token": "telescope"}))
        token_ratios = [
            len(true_cue & set(pat)) / len(pat)
            for mid, pat in pool.patterns.items()
            if pool.entries[mid].content.get("token") == "telescope"
            and "prev" not in pool.entries[mid].content
        ]
        self.assertEqual(min(token_ratios), 16 / 47)  # 0.340425...
        pair_ratios = sorted({
            len(true_cue & set(pat)) / len(pat)
            for mid, pat in pool.patterns.items()
            if pool.entries[mid].content.get("token") == "telescope"
            and "prev" in pool.entries[mid].content
        })
        # Pair patterns are 60 units: the token-only cue covers
        # 16/60 of one. complete() picks the best pattern, so the
        # guard margin above is unchanged.
        self.assertEqual(pair_ratios, [16 / 60])  # 0.266667...
        stranger_cue = set(pool.encode({"token": "qqqv"}))
        false_max = max(
            len(stranger_cue & set(pat)) / len(pat)
            for pat in pool.patterns.values()
        )
        self.assertEqual(false_max, 2 / 47)  # 0.042553... fresh

    def test_plateau_identity_fresh(self):
        tb = _taught([ACOMP, TEL])
        pool = tb.memory.pool
        for thr in (0.05, 0.25, 0.34):
            entry, score = _at(
                tb, "min_cue_overlap", thr,
                lambda: pool.complete({"token": "telescope"})[:2])
            self.assertIsNotNone(entry, f"thr={thr}")
            self.assertEqual(entry.content.get("text"), TEL)
            self.assertEqual(score, 1.0)
            sentry, sscore = _at(
                tb, "min_cue_overlap", thr,
                lambda: pool.complete({"token": "qqqv"})[:2])
            self.assertIsNone(sentry, f"thr={thr}")
            self.assertEqual(sscore, 0.0)
            hit, _ = _at(tb, "min_cue_overlap", thr,
                         lambda: tb._recall_by_tokens(["telescope"]))
            self.assertEqual(hit.content.get("text"), TEL)
            hit, cue = _at(tb, "min_cue_overlap", thr,
                           lambda: tb._recall_by_tokens(["qqqv"]))
            self.assertIsNone(hit)
            self.assertIsNone(cue)

    def test_zero_erases_guard_stranger_falsely_recalls(self):
        tb = _taught([ACOMP, TEL])
        pool = tb.memory.pool
        entry, score = _at(
            tb, "min_cue_overlap", 0.0,
            lambda: pool.complete({"token": "qqqv"})[:2])
        self.assertIsNotNone(entry)
        self.assertEqual(entry.content.get("text"), TEL)
        self.assertEqual(round(score, 6), 0.717391)
        hit, _ = _at(tb, "min_cue_overlap", 0.0,
                     lambda: tb._recall_by_tokens(["qqqv"]))
        self.assertEqual(hit.content.get("text"), TEL)
        # Chat surface agrees: erased guard recalls, default refuses.
        erased = _fresh_respond(
            [TEL, COMP_THE], "min_cue_overlap", 0.0, "qqqv")
        self.assertEqual(erased["mode"], "recall")
        self.assertEqual(erased["text"], TEL)
        guarded = _fresh_respond(
            [TEL, COMP_THE], "min_cue_overlap", 0.25, "qqqv")
        self.assertEqual(guarded["mode"], "spontaneous")

    def test_upper_flip_pool_surface_masked_by_hippo_fallback_fresh(self):
        tb = _taught([ACOMP, TEL])
        pool = tb.memory.pool
        for thr in (0.4, 1.01):
            entry, score = _at(
                tb, "min_cue_overlap", thr,
                lambda: pool.complete({"token": "telescope"})[:2])
            self.assertIsNone(entry, f"thr={thr}")
            self.assertEqual(score, 0.0)
            hit, _ = _at(tb, "min_cue_overlap", thr,
                         lambda: tb._recall_by_tokens(["telescope"]))
            self.assertEqual(hit.content.get("text"), TEL,
                             f"thr={thr} hippocampal fallback")
        # Substrate-evidence surfaces never read min_cue_overlap.
        shared = _taught([TEL, COMP_THE])
        composed = _at(shared, "min_cue_overlap", 1.01,
                       lambda: shared.compose())
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        novel = _at(shared, "min_cue_overlap", 1.01,
                    lambda: shared.generate_novel())
        self.assertEqual(novel["mode"], "generated_novel")
        self.assertEqual(novel["text"], TEL_NORTH)

    def test_standalone_flip_at_true_ratio(self):
        pool = PoolMemory(pool_size=512)
        pool.store("m1", {"item": "beta", "position": 1},
                   emotional_weight=0.9)

        def at(thr, cue):
            saved = pool.min_cue_overlap
            pool.min_cue_overlap = thr
            try:
                return pool.complete(cue)[:2]
            finally:
                pool.min_cue_overlap = saved

        entry, score = at(0.5, {"item": "beta"})
        self.assertIsNotNone(entry)
        self.assertEqual(score, 1.0)
        entry, score = at(0.51, {"item": "beta"})
        self.assertIsNone(entry)  # true ratio is exactly 0.5
        self.assertEqual(score, 0.0)
        sentry, sscore = at(0.25, {"item": "qqqv"})
        self.assertIsNone(sentry)
        self.assertEqual(sscore, 0.0)


class TestPropagationMargin(unittest.TestCase):
    """Propagation verdicts are identical across [0.0, 0.34]."""

    def test_plateau_identity_shared(self):
        tb = _taught([TEL, COMP_THE])
        pool = tb.memory.pool
        for thr in (0.0, 0.12, 0.34):
            seq = _at(tb, "propagation_threshold", thr,
                      lambda: tb._sequential_substrate_evidence(
                          ["the", "telescope", "shows", "north"]))
            self.assertEqual(
                [s["overlap"] for s in seq["steps"]],
                [1.0, 1.0, 1.0, 1.0], f"thr={thr}")
            self.assertTrue(seq["validated"])
            inv = _at(tb, "propagation_threshold", thr,
                      lambda: tb._sequential_substrate_evidence(
                          ["qqqv", "shows", "north"]))
            self.assertEqual(
                [s["overlap"] for s in inv["steps"]],
                [0.0, 0.0, 1.0], f"thr={thr}")
            self.assertFalse(inv["validated"])
            entry, score = _at(
                tb, "propagation_threshold", thr,
                lambda: pool.complete({"token": "telescope"})[:2])
            self.assertIsNotNone(entry, f"thr={thr}")
            self.assertEqual(score, 1.0)
            sentry, sscore = _at(
                tb, "propagation_threshold", thr,
                lambda: pool.complete({"token": "qqqv"})[:2])
            self.assertIsNone(sentry, f"thr={thr}")
            self.assertEqual(sscore, 0.0)
            composed = _at(tb, "propagation_threshold", thr,
                           lambda: tb.compose())
            self.assertEqual(composed["mode"], "composed")
            self.assertEqual(composed["text"], TEL_NORTH)
            pred = _at(tb, "propagation_threshold", thr,
                       lambda: tb.predict_next("the telescope shows"))
            self.assertEqual(pred["mode"], "prediction")
            self.assertEqual(pred["token"], "rings")
            gen = _at(tb, "propagation_threshold", thr,
                      lambda: tb.generate())
            self.assertEqual(gen["mode"], "generated")
            self.assertEqual(gen["text"], TEL)
            novel = _at(tb, "propagation_threshold", thr,
                        lambda: tb.generate_novel())
            self.assertEqual(novel["mode"], "generated_novel")
            self.assertEqual(novel["text"], TEL_NORTH)

    def test_first_flips_above_the_plateau(self):
        # Distinct-start predict flipped between 0.65 and 0.8
        # under pair-coded sequential cues (was between 0.34 and
        # 0.4 with per-token cues) before the scoped start-pair
        # gate. Under the scoped gate step 0 is pair-cued (the
        # is an attested line start), so the prediction holds at
        # 0.8 and 1.01; a probe holds even at 1000.0 with degraded
        # overlaps still >= 0.35 (the=0.5, telescope=0.516667,
        # shows=0.52459, rings=0.516667 at >= 3.0).
        distinct = _taught([ACOMP, TEL])
        ok = _at(distinct, "propagation_threshold", 0.34,
                 lambda: distinct.predict_next("the telescope shows"))
        self.assertEqual(ok["mode"], "prediction")
        self.assertEqual(ok["token"], "rings")
        ok = _at(distinct, "propagation_threshold", 0.65,
                 lambda: distinct.predict_next("the telescope shows"))
        self.assertEqual(ok["mode"], "prediction")
        held = _at(distinct, "propagation_threshold", 0.8,
                   lambda: distinct.predict_next(
                       "the telescope shows"))
        self.assertEqual(held["mode"], "prediction")
        self.assertEqual(held["token"], "rings")
        held = _at(distinct, "propagation_threshold", 1.01,
                   lambda: distinct.predict_next(
                       "the telescope shows"))
        self.assertEqual(held["mode"], "prediction")
        self.assertEqual(held["token"], "rings")
        # Disjoint zebra prediction no longer flips at 0.5: it
        # holds even at 1.01 (pair cues self-cover at >= 0.35).
        disjoint = _taught([TEL, ZEBRA])
        ok = _at(disjoint, "propagation_threshold", 0.5,
                 lambda: disjoint.predict_next("zebra stripes"))
        self.assertEqual(ok["mode"], "prediction")
        self.assertEqual(ok["token"], "glow")
        ok = _at(disjoint, "propagation_threshold", 1.01,
                 lambda: disjoint.predict_next("zebra stripes"))
        self.assertEqual(ok["mode"], "prediction")
        self.assertEqual(ok["token"], "glow")
        # Shared-start surfaces hold at 0.65 and even at 1.01.
        shared = _taught([TEL, COMP_THE])
        ok = _at(shared, "propagation_threshold", 0.65,
                 lambda: shared.predict_next("the telescope shows"))
        self.assertEqual(ok["mode"], "prediction")
        ok = _at(shared, "propagation_threshold", 1.01,
                 lambda: shared.predict_next("the telescope shows"))
        self.assertEqual(ok["mode"], "prediction")
        self.assertEqual(ok["token"], "rings")
        entry, score = _at(
            shared, "propagation_threshold", 0.65,
            lambda: shared.memory.pool.complete(
                {"token": "telescope"})[:2])
        self.assertIsNotNone(entry)
        self.assertEqual(entry.content.get("text"), TEL)
        self.assertEqual(score, 1.0)
        # At propagation 1.01 the pair-cued surfaces still
        # validate; the refusal flip comes from
        # completion_threshold instead.
        novel = _at(shared, "propagation_threshold", 1.01,
                    lambda: shared.generate_novel())
        self.assertEqual(novel["mode"], "generated_novel")
        self.assertEqual(novel["text"], TEL_NORTH)
        composed = _at(shared, "propagation_threshold", 1.01,
                       lambda: shared.compose())
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        novel = _at(shared, "completion_threshold", 1.01,
                    lambda: shared.generate_novel())
        self.assertEqual(novel["mode"], "no_novel_generation")
        self.assertEqual(novel["reason"], "no_novel_crossing")
        composed = _at(shared, "completion_threshold", 1.01,
                       lambda: shared.compose())
        self.assertEqual(composed["mode"], "no_composition")

    def test_respond_and_say_plateau(self):
        for thr in (0.0, 0.12, 0.34):
            recalled = _fresh_respond(
                [TEL, COMP_THE], "propagation_threshold", thr,
                "telescope")
            self.assertEqual(recalled["mode"], "recall", f"thr={thr}")
            self.assertEqual(recalled["text"], TEL)
            composed = _fresh_respond(
                [TEL, COMP_THE], "propagation_threshold", thr,
                "telescope compass")
            self.assertEqual(composed["mode"], "composed", f"thr={thr}")
            self.assertEqual(composed["text"], TEL_NORTH)
        zebra = _fresh_respond(
            [TEL, ZEBRA], "propagation_threshold", 0.12, "zebra")
        self.assertEqual(zebra["mode"], "recall")
        self.assertEqual(zebra["text"], ZEBRA)
        # Propagation 1.01 no longer flips the composed reply:
        # pair cues self-cover their patterns at >= 0.35 with no
        # propagation. The flip now comes from
        # completion_threshold 1.01 instead.
        held = _fresh_respond(
            [TEL, COMP_THE], "propagation_threshold", 1.01,
            "telescope compass")
        self.assertEqual(held["mode"], "composed")
        self.assertEqual(held["text"], TEL_NORTH)
        flipped = _fresh_respond(
            [TEL, COMP_THE], "completion_threshold", 1.01,
            "telescope compass")
        self.assertEqual(flipped["mode"], "recall")
        self.assertEqual(flipped["text"], TEL)
        # say() speaks the same novel crossing at 0.12 and 0.34.
        for thr in (0.12, 0.34):
            tb = _taught([TEL, COMP_THE])
            tb.memory.pool.propagation_threshold = thr
            self.assertEqual(tb.say(), TEL_NORTH, f"thr={thr}")


if __name__ == "__main__":
    unittest.main()
