"""Pins for the shipped scoped start-pair gate (version 0.16.0).

Sequential substrate evidence step 0 is now pair-scored against
eligible line-start pair patterns (cue {"prev": "", "token": tok})
only when the first token is attested as a line start in an
eligible composition source. When the first token is never an
eligible line start, step 0 keeps the exact pre-existing token
cue/scoring bit-identical. That scope is the whole design: the
naive every-sequence start-pair gate probed in
tests/test_start_pair_gate.py separated perfectly but flipped
canonical mid-line predict_next modes ("shows", "telescope");
the scoped gate keeps those fragment prefixes token-scored
while line-start generation (compose candidates and
generate_novel paths always build from attested starts, and
generate prefixes always start at one) substrate-proves its
first token against line-start pair patterns.

Measured shipped-vs-scoped over fresh distinct/shared/disjoint,
after-sleep and own-speech-blocked brains: every canonical
spoken line/mode identical (predict_next fragments and
line-start prefixes, generate/generate_novel/compose, the
repeated respond("a") sequence crossing still at turn 8, and a
ten-turn say() sequence). The only evidence moves are step-0
overlaps/drive counters on attested-start sequences: fresh and
after sleep still 1.0; own-speech-blocked a 1.0 -> 0.762712 and
the 1.0 -> 0.75; disjoint zebra 0.978261 -> 0.983333 -- verdicts
unchanged, all far above the unchanged 0.35. Thresholds
0.35/0.25/0.12 and prompt/own-speech eligibility are unchanged:
pair patterns are still stored only for eligible hear() lines
and scored only against eligible texts. Still attested
adjacency, not grammar; the bag gate remains per-token, and a
mid-line fragment is judged from its second token on.
"""

import unittest

from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
ACOMP = "a compass shows north"
ZEBRA = "zebra stripes glow"


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _own_many(tb, n=30):
    texts = [text for text, _tokens in tb._composition_sources()]
    for i in range(n):
        tb.hear(texts[i % len(texts)], speaker=tb.name)


def _seq(tb, toks):
    ev = tb._sequential_substrate_evidence(list(toks))
    return ev, [s["overlap"] for s in ev["steps"]]


# Step-0 cue identity is pinned by cue/completed units (and the
# step overlap asserted alongside): drive_and_complete is stateful
# (residual membrane/refractory state), so drive_spikes /
# spiked_units from a second drive after the evidence call are NOT
# expected to reproduce the step-0 counts -- measured mismatches
# there (e.g. 299 vs 267) are state, not cue, differences.
_FIELDS = ("cue_units", "completed_units")


def _drive_fields(tb, cue):
    driven = tb.memory.pool.drive_and_complete(set(cue))
    return {k: driven[k] for k in _FIELDS}


def _step0_fields(step):
    return {k: step[k] for k in _FIELDS}


class TestScopedStartPairStep0(unittest.TestCase):
    def test_attested_starts_pair_scored_fresh_and_sleep(self):
        tb = _taught([ACOMP, TEL])
        for toks, first in ((ACOMP.split(), "a"), (TEL.split(), "the")):
            ev, overlaps = _seq(tb, toks)
            self.assertTrue(ev["validated"])
            self.assertEqual(overlaps[0], 1.0)
            self.assertIsNone(ev["steps"][0]["prev_token"])
            pair_cue = tb.memory.pool.encode({"prev": "", "token": first})
            self.assertEqual(_step0_fields(ev["steps"][0]),
                             _drive_fields(tb, pair_cue))
        tb.brain.sleep(cycles=1)
        for toks in (ACOMP.split(), TEL.split()):
            ev, overlaps = _seq(tb, toks)
            self.assertTrue(ev["validated"])
            self.assertEqual(overlaps[0], 1.0)

    def test_blocked_and_disjoint_step0_values(self):
        tb = _taught([ACOMP, TEL])
        _own_many(tb)
        ev, overlaps = _seq(tb, ACOMP.split())
        self.assertTrue(ev["validated"])
        self.assertEqual(overlaps,
                         [0.762712, 0.746032, 0.754098, 0.774194])
        ev, overlaps = _seq(tb, TEL.split())
        self.assertTrue(ev["validated"])
        self.assertEqual(overlaps,
                         [0.75, 0.766667, 0.754098, 0.766667])

        dis = _taught([TEL, ZEBRA])
        ev, overlaps = _seq(dis, ZEBRA.split())
        self.assertTrue(ev["validated"])
        self.assertEqual(overlaps, [0.983333, 1.0, 1.0])
        pair_cue = dis.memory.pool.encode({"prev": "", "token": "zebra"})
        self.assertEqual(_step0_fields(ev["steps"][0]),
                         _drive_fields(dis, pair_cue))

    def test_midline_fragments_token_scored_bit_identical(self):
        tb = _taught([ACOMP, TEL])
        for toks, first_overlap in (
                (["shows", "north"], 1.0),
                (["compass", "shows", "north"], 0.978723),
                (["telescope", "north"], 1.0)):
            ev, overlaps = _seq(tb, toks)
            self.assertEqual(overlaps[0], first_overlap, toks)
            token_cue = tb.memory.pool.encode({"token": toks[0]})
            self.assertEqual(_step0_fields(ev["steps"][0]),
                             _drive_fields(tb, token_cue), toks)
        ev, overlaps = _seq(tb, ["shows", "north"])
        self.assertTrue(ev["validated"])
        self.assertEqual(overlaps, [1.0, 0.983871])
        ev, overlaps = _seq(tb, ["zebra", "shows", "north"])
        self.assertFalse(ev["validated"])
        self.assertEqual(overlaps, [0.0, 0.0, 0.983871])


class TestScopedSurfacesPreserved(unittest.TestCase):
    def test_predict_next_fragments_and_linestart_prefixes(self):
        tb = _taught([ACOMP, TEL])
        pred = tb.predict_next("shows")
        self.assertEqual((pred["mode"], pred["token"]),
                         ("prediction", "north"))
        token_cue = tb.memory.pool.encode({"token": "shows"})
        self.assertEqual(_step0_fields(pred["substrate"]["steps"][0]),
                         _drive_fields(tb, token_cue))
        pred = tb.predict_next("telescope")
        self.assertEqual((pred["mode"], pred["token"]),
                         ("prediction", "shows"))
        pred = tb.predict_next("the telescope shows")
        self.assertEqual((pred["mode"], pred["token"]),
                         ("prediction", "rings"))
        pair_cue = tb.memory.pool.encode({"prev": "", "token": "the"})
        self.assertEqual(_step0_fields(pred["substrate"]["steps"][0]),
                         _drive_fields(tb, pair_cue))
        self.assertEqual(pred["substrate"]["steps"][0]["overlap"], 1.0)

    def test_generation_surfaces_fresh_sleep_blocked(self):
        tb = _taught([ACOMP, TEL])
        self.assertEqual(tb.generate("a")["text"], ACOMP)
        self.assertEqual(tb.generate("the")["text"], TEL)
        novel = tb.generate_novel("the")
        self.assertEqual((novel["mode"], novel["text"]),
                         ("generated_novel", "the telescope shows north"))
        composed = tb.compose()
        self.assertEqual((composed["mode"], composed["text"]),
                         ("composed", "a compass shows rings"))
        tb.brain.sleep(cycles=1)
        gen = tb.generate("a")
        self.assertEqual((gen["mode"], gen["text"]), ("generated", ACOMP))
        novel = tb.generate_novel("a")
        self.assertEqual(novel["mode"], "generated_novel")

        blocked = _taught([ACOMP, TEL])
        _own_many(blocked)
        self.assertEqual(blocked.generate("a")["text"], ACOMP)
        self.assertEqual(blocked.generate("the")["text"], TEL)


class TestScopedEligibilityAndThresholds(unittest.TestCase):
    def test_thresholds_unchanged(self):
        tb = _taught([ACOMP, TEL])
        self.assertEqual(tb.memory.pool.completion_threshold, 0.35)
        self.assertEqual(tb.memory.pool.min_cue_overlap, 0.25)
        self.assertEqual(tb.memory.pool.propagation_threshold, 0.12)

    def test_prompt_and_own_speech_store_no_start_pair_evidence(self):
        for mode in ("prompt", "own"):
            tb = _taught([ACOMP, TEL])
            if mode == "prompt":
                tb.respond(ZEBRA)
            else:
                tb.hear(ZEBRA, speaker=tb.name)
            starts = {toks[0] for _text, toks
                      in tb._composition_sources() if toks}
            self.assertNotIn("zebra", starts, mode)
            eligible = {text for text, _toks in tb._composition_sources()}
            pair_cue = tb.memory.pool.encode({"prev": "", "token": "zebra"})
            driven = tb.memory.pool.drive_and_complete(set(pair_cue))
            self.assertEqual(
                tb._best_pair_overlap("", "zebra",
                                      driven["completed"], eligible),
                0.0, mode)
            ev, _overlaps = _seq(tb, ZEBRA.split())
            self.assertFalse(ev["validated"], mode)
            token_cue = tb.memory.pool.encode({"token": "zebra"})
            self.assertEqual(_step0_fields(ev["steps"][0]),
                             _drive_fields(tb, token_cue), mode)


class TestScopedLongitudinalSequences(unittest.TestCase):
    def test_repeated_respond_a_sequence_unchanged(self):
        tb = _taught([ACOMP, TEL])
        seq = []
        for _ in range(12):
            r = tb.respond("a")
            seq.append((r.get("mode"), r.get("text", "")))
        self.assertEqual(
            seq,
            [("recall", ACOMP)] * 7
            + [("generated_novel", "a compass shows rings")]
            + [("recall", ACOMP)] * 2
            + [("recall", "a")] * 2)

    def test_say_sequence_unchanged(self):
        tb = _taught([ACOMP, TEL])
        self.assertEqual(
            [tb.say() for _ in range(10)],
            ["the telescope shows north", "a compass shows rings",
             "the telescope shows rings", "the telescope shows rings",
             "the telescope shows rings", "the telescope shows rings",
             "the telescope shows rings", "a compass shows north",
             "a compass shows rings", "a compass shows north"])


if __name__ == "__main__":
    unittest.main()
