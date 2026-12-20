"""Pins for the start-pair step-0 probe (probe-first; not shipped).

Sequential substrate evidence scores step 0 by token only and every
later step by heard pairs (prev, token) since pair-coded storage
shipped (0.15.0). The remaining gap: a sequence whose first token is
attested but never a line start passes step 0 -- e.g. shipped
[shows, north] and [compass, shows, north] validate as subsequences
of a taught line, and a reversed line passes step 0 before failing
every pair step.

This chunk probed scoring step 0 against attested line-start pair
patterns (cue {"prev": "", "token": tok}, scored only against
eligible {"speaker", "prev", "token", "text"} patterns with
prev="") instead. Measured on canonical brains (fresh distinct /
shared / disjoint, after sleep, own-speech-blocked), that scoring
separates perfectly at the unchanged 0.35 gate: correct and
crossing starts score 1.0 fresh and after sleep (disjoint zebra
0.983333; blocked a=0.762712, the=0.75) while every attested
non-start token scores exactly 0.0 (no line-start pair pattern
exists for it) and invented tokens score 0.0.

It is NOT shipped, because the shipped function is shared with
predict_next fragment prefixes: a naive step-0 pair gate also
gates prefixes that legitimately start mid-line. Measured by
monkeypatch simulation below, predict_next("shows") and
predict_next("telescope") flip from prediction to
no_prediction / no_substrate_validated_candidate -- canonical
modes, pinned in tests/test_prediction.py and the prediction demo,
that step 0 token scoring deliberately preserves ("mid-line
fragment prefixes still work", tests/test_order_sensitivity.py).
Whole-line spoken surfaces (generate / generate_novel / compose /
recall) are unchanged under the simulation fresh, and the
compose/generate searches already restrict candidates to attested
starts, so the gate would only re-score unreachable starts while
breaking deliberate fragment prediction. Zero behaviour change;
version stays 0.15.0. Still attested adjacency, not grammar.
"""

import unittest

from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
ACOMP = "a compass shows north"
COMP_THE = "the compass shows north"
TEL_NORTH = "the telescope shows north"
ZEBRA = "zebra stripes glow"
REV = ["rings", "shows", "telescope", "the"]


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _own_many(tb, n=30):
    texts = [text for text, _tokens in tb._composition_sources()]
    for i in range(n):
        tb.hear(texts[i % len(texts)], speaker=tb.name)


def _start_pair_overlap(tb, tok):
    """Proposed step-0 scoring: pair cue {prev="", token} driven
    through the pool, scored only against eligible line-start pair
    patterns via the shipped _best_pair_overlap."""
    pool = tb.memory.pool
    eligible = {text for text, _toks in tb._composition_sources()}
    cue = set(pool.encode({"prev": "", "token": tok}))
    driven = pool.drive_and_complete(cue)
    return tb._best_pair_overlap("", tok, driven["completed"], eligible)


def _seq(tb, toks):
    ev = tb._sequential_substrate_evidence(list(toks))
    return ev["validated"], [s["overlap"] for s in ev["steps"]]


def _naive_pair_seq(tb):
    """Monkeypatch stand-in for a shipped naive start-pair gate:
    identical to the shipped sequential evidence except step 0 also
    cues {"prev": "", "token"} and scores pair patterns."""
    pool = tb.memory.pool
    threshold = pool.completion_threshold
    eligible = {text for text, _toks in tb._composition_sources()}

    def seq(tokens):
        tokens = list(tokens)
        steps = []
        total = 0
        for position, tok in enumerate(tokens):
            prev = tokens[position - 1] if position > 0 else ""
            if position == 0:
                cue = set(pool.encode({"prev": "", "token": tok}))
            else:
                cue = set(pool.encode({"prev": prev, "token": tok}))
            driven = pool.drive_and_complete(cue)
            if position == 0:
                overlap = tb._best_pair_overlap(
                    "", tok, driven["completed"], eligible)
            else:
                overlap = tb._best_pair_overlap(
                    prev, tok, driven["completed"], eligible)
            steps.append({
                "position": position, "token": tok,
                "prev_token": prev if position > 0 else None,
                "drive_spikes": driven["drive_spikes"],
                "spiked_units": driven["spiked_units"],
                "cue_units": driven["cue_units"],
                "completed_units": driven["completed_units"],
                "overlap": overlap, "validated": overlap >= threshold,
            })
            total += driven["drive_spikes"]
        return {"validated": bool(steps) and all(
                    s["validated"] for s in steps),
                "steps": steps, "drive_spikes": total,
                "threshold": threshold, "candidates_tried": 1}

    return seq


class TestStartPairScoringSeparates(unittest.TestCase):
    def test_fresh_distinct_correct_starts_pass_nonstarts_zero(self):
        tb = _taught([ACOMP, TEL])
        # Correct / crossing starts separate at 0.35.
        self.assertEqual(_start_pair_overlap(tb, "a"), 1.0)
        self.assertEqual(_start_pair_overlap(tb, "the"), 1.0)
        # Every attested non-start token: no ("", tok) pair pattern.
        for tok in ("compass", "shows", "north", "telescope", "rings"):
            self.assertEqual(_start_pair_overlap(tb, tok), 0.0, tok)
        # Invented tokens refuse either way.
        self.assertEqual(_start_pair_overlap(tb, "zebra"), 0.0)
        self.assertEqual(_start_pair_overlap(tb, "qxzvblorp"), 0.0)
        # Shipped contrast (the gap): non-start-first subsequences
        # validate today via token-scored step 0 + pair steps.
        validated, overlaps = _seq(tb, ["shows", "north"])
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 0.983871])
        validated, overlaps = _seq(tb, ["compass", "shows", "north"])
        self.assertTrue(validated)
        self.assertEqual(overlaps, [0.978723, 0.95082, 0.983871])
        # Reversed: shipped passes step 0 then fails every pair.
        validated, overlaps = _seq(tb, REV)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0, 0.0])

    def test_separation_survives_sleep(self):
        tb = _taught([ACOMP, TEL])
        tb.brain.sleep(cycles=1)
        self.assertEqual(_start_pair_overlap(tb, "a"), 1.0)
        self.assertEqual(_start_pair_overlap(tb, "the"), 1.0)
        for tok in ("telescope", "rings", "shows"):
            self.assertEqual(_start_pair_overlap(tb, tok), 0.0, tok)

    def test_separation_in_own_speech_blocked_state(self):
        tb = _taught([ACOMP, TEL])
        _own_many(tb)
        # Correct starts dip but stay far above 0.35.
        self.assertEqual(_start_pair_overlap(tb, "a"), 0.762712)
        self.assertEqual(_start_pair_overlap(tb, "the"), 0.75)
        for tok in ("compass", "shows", "north", "telescope", "rings"):
            self.assertEqual(_start_pair_overlap(tb, tok), 0.0, tok)
        # Shipped blocked correct lines still validate (step 0 = 1.0
        # token-scored there); proposed step 0 would too (above).
        validated, _overlaps = _seq(tb, ACOMP.split())
        self.assertTrue(validated)

    def test_disjoint_and_shared_start_values(self):
        dis = _taught([TEL, ZEBRA])
        self.assertEqual(_start_pair_overlap(dis, "the"), 1.0)
        self.assertEqual(_start_pair_overlap(dis, "zebra"), 0.983333)
        self.assertEqual(_start_pair_overlap(dis, "stripes"), 0.0)
        self.assertEqual(_start_pair_overlap(dis, "glow"), 0.0)

        shared = _taught([COMP_THE, TEL])
        self.assertEqual(_start_pair_overlap(shared, "the"), 1.0)
        self.assertEqual(_start_pair_overlap(shared, "telescope"), 0.0)
        self.assertEqual(_start_pair_overlap(shared, "north"), 0.0)


class TestWhyNotShippedNaiveGateBreaksFragments(unittest.TestCase):
    def test_shipped_midline_prefixes_predict(self):
        tb = _taught([ACOMP, TEL])
        pred = tb.predict_next("shows")
        self.assertEqual(pred["mode"], "prediction")
        self.assertEqual(pred["token"], "north")
        pred = tb.predict_next("telescope")
        self.assertEqual(pred["mode"], "prediction")
        self.assertEqual(pred["token"], "shows")

    def test_naive_gate_flips_fragment_modes_but_not_spoken_lines(self):
        # Fresh distinct brain per surface, shipped vs naive-patched
        # sequential evidence (same brain factory, same seed).
        def fresh():
            return _taught([ACOMP, TEL])

        tb = fresh()
        seq = _naive_pair_seq(tb)
        original = tb._sequential_substrate_evidence
        tb._sequential_substrate_evidence = seq
        try:
            pred = tb.predict_next("shows")
            self.assertEqual(pred["mode"], "no_prediction")
            self.assertEqual(pred["reason"],
                             "no_substrate_validated_candidate")
            pred = tb.predict_next("telescope")
            self.assertEqual(pred["mode"], "no_prediction")
            self.assertEqual(pred["reason"],
                             "no_substrate_validated_candidate")
            # Prefixes that do start at a line start still predict.
            pred = tb.predict_next("the telescope shows")
            self.assertEqual(pred["mode"], "prediction")
            self.assertEqual(pred["token"], "rings")
        finally:
            tb._sequential_substrate_evidence = original

        tb = fresh()
        tb._sequential_substrate_evidence = _naive_pair_seq(tb)
        gen = tb.generate()
        self.assertEqual(gen["mode"], "generated")
        self.assertEqual(gen["text"], ACOMP)
        novel = tb.generate_novel()
        self.assertEqual(novel["mode"], "generated_novel")
        self.assertEqual(novel["text"], "a compass shows rings")
        composed = tb.compose()
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], "a compass shows rings")


class TestShippedStep0Unchanged(unittest.TestCase):
    def test_threshold_and_step0_token_scoring_pinned(self):
        tb = _taught([ACOMP, TEL])
        self.assertEqual(tb.memory.pool.completion_threshold, 0.35)
        ev = tb._sequential_substrate_evidence(ACOMP.split())
        self.assertEqual(ev["steps"][0]["overlap"], 1.0)
        self.assertIsNone(ev["steps"][0]["prev_token"])
        # Canonical one-shot surfaces (shipped behaviour, unchanged
        # by this chunk).
        pred = tb.predict_next("the telescope shows")
        self.assertEqual((pred["mode"], pred["token"]),
                         ("prediction", "rings"))
        gen = tb.generate("the")
        self.assertEqual((gen["mode"], gen["text"]), ("generated", TEL))
        novel = tb.generate_novel("the")
        self.assertEqual(novel["mode"], "generated_novel")
        self.assertEqual(novel["text"], TEL_NORTH)


if __name__ == "__main__":
    unittest.main()
