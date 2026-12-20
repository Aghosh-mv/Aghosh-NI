"""Pins for shipped pair-coded storage (PR #23, version 0.15.0).

PR #22 probed pair-addition storage in simulation and declined to
ship it because hear() storage/replay/counters rewrite. This chunk
ships the P1-style variant measured there, with two delimiters:

- pair patterns ``{"speaker", "prev", "token", "text"}`` (one per
  attested adjacency, ``prev=""`` at line start) are stored in
  ``hear()`` only for eligible fragment sources -- respond()
  prompts (``_fragment_source=False``) and the brain's own speech
  store no pair patterns, so a prompt-only or own-speech-only
  adjacency can never become pair evidence;
- sequential step 0 keeps the shipped token cue/scoring (a lone
  first token has no predecessor in the candidate), while every
  later step cues ``{"prev", "token"}`` and scores only pair
  patterns whose text is an eligible composition source.

Measured on the canonical distinct teach (``a compass shows
north`` + ``the telescope shows rings``): correct and novel-crossing
steps validate at the unchanged 0.35 threshold (minimum 0.95082),
wrong-order/unattested steps after the first score exactly 0.0,
invented tokens refuse, and spoken lines/modes on the canonical
surfaces are identical to the pre-change brain while storage
counters move exactly as PR #22 measured (patterns 10 -> 18,
synapses 11304 -> 20572, teach drive spikes 3003 -> 5421; sleep
replays 18 with 51260 strengthenings). The token-link cue margin
PR #21 pinned (16/47 = 0.340425... over token-link patterns) is
preserved; pair patterns are larger (60 units), so a token-only
cue covers 16/60 of a pair pattern, but pool complete() still
picks the token-link pattern. Bag completion remains per-token;
pair coding makes the sequential substrate gate itself
order-sensitive for steps after the first. Still attested
adjacency, not grammar or semantics.
"""

import unittest

from ni.conversation import TalkableBrain, tokenize

TEL = "the telescope shows rings"
ACOMP = "a compass shows north"
TEL_NORTH = "the telescope shows north"
ZEBRA = "zebra stripes glow"
REV = ["rings", "shows", "telescope", "the"]


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _seq(tb, toks):
    ev = tb._sequential_substrate_evidence(list(toks))
    return ev["validated"], [s["overlap"] for s in ev["steps"]]


def _pair_entries(tb):
    return [e for e in tb.memory.pool.entries.values()
            if "prev" in e.content]


class TestPairStorageShape(unittest.TestCase):
    def test_token_and_pair_links_stored_for_taught_lines(self):
        tb = _taught([ACOMP, TEL])
        token_links = [e for e in tb.memory.pool.entries.values()
                       if "token" in e.content and "prev" not in e.content]
        self.assertEqual(len(token_links), 8)
        for entry in token_links:
            self.assertEqual(set(entry.content),
                             {"speaker", "token", "text"})
        pairs = _pair_entries(tb)
        self.assertEqual(len(pairs), 8)
        for entry in pairs:
            self.assertEqual(set(entry.content),
                             {"speaker", "prev", "token", "text"})
        self.assertEqual(
            {(e.content["prev"], e.content["token"]) for e in pairs},
            {("", "a"), ("a", "compass"), ("compass", "shows"),
             ("shows", "north"), ("", "the"), ("the", "telescope"),
             ("telescope", "shows"), ("shows", "rings")})
        stats = tb.memory.pool.get_stats()
        self.assertEqual(stats["patterns_stored"], 18)
        self.assertEqual(stats["recurrent_weights"], 20572)
        self.assertEqual(stats["drive_spikes"], 5421)

    def test_sequential_steps_carry_prev_token(self):
        tb = _taught([ACOMP, TEL])
        ev = tb._sequential_substrate_evidence(ACOMP.split())
        self.assertEqual([s["prev_token"] for s in ev["steps"]],
                         [None, "a", "compass", "shows"])


class TestPairScoringSeparates(unittest.TestCase):
    def test_correct_and_crossing_validate_wrong_order_fails(self):
        tb = _taught([ACOMP, TEL])
        validated, overlaps = _seq(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 0.984127, 0.95082, 0.983871])
        validated, overlaps = _seq(tb, TEL_NORTH.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 1.0, 1.0, 0.983871])
        validated, overlaps = _seq(tb, REV)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0, 0.0])
        validated, overlaps = _seq(tb, ["telescope", "north"])
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0])
        validated, overlaps = _seq(tb, ["zebra", "shows", "north"])
        self.assertFalse(validated)
        self.assertEqual(overlaps, [0.0, 0.0, 0.983871])

    def test_separation_survives_sleep(self):
        tb = _taught([ACOMP, TEL])
        slept = tb.brain.sleep(cycles=1)
        self.assertEqual(slept["replayed_memories"], 18)
        validated, overlaps = _seq(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 0.984127, 0.95082, 0.983871])
        validated, overlaps = _seq(tb, REV)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0, 0.0])


class TestPromptAndOwnSpeechDecision(unittest.TestCase):
    def test_respond_prompt_stores_no_pair_patterns(self):
        tb = _taught([ACOMP, TEL])
        result = tb.respond(ZEBRA)
        self.assertEqual(result["mode"], "spontaneous")
        pairs = _pair_entries(tb)
        self.assertEqual(len(pairs), 8)
        self.assertEqual(
            [e for e in pairs if e.content.get("text") == ZEBRA], [])
        # The prompt's token links exist (recall by content is
        # unchanged) but its adjacencies score 0.0 as pair steps.
        validated, overlaps = _seq(tb, ZEBRA.split())
        self.assertFalse(validated)
        self.assertEqual(overlaps, [0.673913, 0.0, 0.0])

    def test_own_speech_stores_no_pair_patterns(self):
        tb = _taught([TEL, ZEBRA])
        # An adjacency heard only as the brain's own speech.
        tb.hear(TEL_NORTH, speaker=tb.name)
        self.assertEqual(
            [e for e in _pair_entries(tb)
             if e.content.get("speaker") == tb.name], [])
        validated, overlaps = _seq(tb, TEL_NORTH.split())
        self.assertFalse(validated)
        self.assertEqual(overlaps[-1], 0.0)


class TestCanonicalSurfacesPreserved(unittest.TestCase):
    def test_spoken_lines_and_margins(self):
        tb = _taught([ACOMP, TEL])
        pred = tb.predict_next("the telescope shows")
        self.assertEqual(pred["mode"], "prediction")
        self.assertEqual(pred["token"], "rings")
        gen = tb.generate("the")
        self.assertEqual(gen["mode"], "generated")
        self.assertEqual(gen["text"], TEL)
        novel = tb.generate_novel("the")
        self.assertEqual(novel["mode"], "generated_novel")
        self.assertEqual(novel["text"], TEL_NORTH)
        self.assertTrue(novel["novel"])
        # Spike totals are sequence-dependent evidence (3227 in
        # the probe's call sequence, 3560 in this one), so only
        # positivity is pinned here; the transition-probe file
        # pins equality across identically taught brains.
        self.assertGreater(novel["total_drive_spikes"], 0)
        composed = tb.compose("telescope")
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        # PR #21 margins preserved on token-link patterns, and the
        # stranger guard still refuses a stranger cue.
        pool = tb.memory.pool
        cue = set(pool.encode({"token": "telescope"}))
        ratios = [len(cue & set(pat)) / len(pat)
                  for mid, pat in pool.patterns.items()
                  if pool.entries[mid].content.get("token") == "telescope"
                  and "prev" not in pool.entries[mid].content]
        self.assertEqual(min(ratios), 16 / 47)
        entry, score, _ = pool.complete({"token": "telescope"})
        self.assertIsNotNone(entry)
        self.assertEqual(entry.content.get("text"), TEL)
        self.assertEqual(score, 1.0)
        entry, score, _ = pool.complete({"token": "qqqv"})
        self.assertIsNone(entry)
        self.assertEqual(score, 0.0)
        self.assertEqual(tokenize(TEL), TEL.split())


if __name__ == "__main__":
    unittest.main()
