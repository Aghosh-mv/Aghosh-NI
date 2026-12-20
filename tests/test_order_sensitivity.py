"""Pins for pair-coded substrate order sensitivity (shipped).

PR #20 pinned that substrate validation was order-blind with
per-token pool codes: every attested token overlapped 1.0 per
step in every order, and order was enforced only by attested
transitions in candidate search. PR #22 probed transition-coded
storage in simulation (pair patterns ``{"speaker", "prev",
"token", "text"}`` separate correct from wrong-order/unattested
at the unchanged 0.35 threshold) and declined to ship it because
shipping rewrites hear() storage, sleep replay and pinned
counters. This chunk ships that pair-coded storage (version
0.15.0), with two delimiters measured in the probe:

- pair patterns are stored only for eligible fragment sources:
  respond() prompts and the brain's own speech store no pair
  patterns, so prompt-only/own-speech-only adjacencies never
  attest a step (pinned in tests/test_pair_coded_storage.py);
- sequential step 0 keeps the token cue and best token-link
  scoring (a lone first token has no predecessor in the
  candidate to test -- mid-line fragment prefixes still work),
  while every step after the first cues ``{"prev", "token"}``
  and scores only pair patterns from eligible sources.

Measured shipped behaviour on canonical fresh brains
(distinct-start, shared-start, disjoint; after sleep; and in an
own-speech-blocked state): correct verbatim lines and novel
crossings validate (fresh distinct minimum 0.95082; blocked-state
minimum 0.746032 under the hear-own-speech loop below), every
wrong-order or unattested-adjacency step after the first scores
exactly 0.0, and invented tokens still refuse. Step 0 remains
token-scored by design, so a reversed line passes step 0 and
fails every later step. The bag gate remains per-token; pair
coding makes the sequential substrate gate itself
order-sensitive. Honest boundary unchanged: attested adjacency,
not grammar or semantics.
"""

import unittest

from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMP_THE = "the compass shows north"
ACOMP = "a compass shows north"
TEL_NORTH = "the telescope shows north"
ZEBRA = "zebra stripes glow"

REVERSED_TEL = ["rings", "shows", "telescope", "the"]
NST = ["north", "shows", "the"]


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _seq(tb, toks):
    ev = tb._sequential_substrate_evidence(list(toks))
    return ev["validated"], [s["overlap"] for s in ev["steps"]]


def _own_many(tb, n=30):
    """Mirror of tests.test_generation_replies._own_many: store the
    taught lines repeatedly as the brain's own speech."""
    texts = [text for text, _tokens in tb._composition_sources()]
    for i in range(n):
        tb.hear(texts[i % len(texts)], speaker=tb.name)


class TestSubstrateIsPairSensitive(unittest.TestCase):

    def test_wrong_order_attested_tokens_fail_after_first_step(self):
        tb = _taught([ACOMP, TEL])
        validated, overlaps = _seq(tb, REVERSED_TEL)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0, 0.0])
        validated, overlaps = _seq(tb, NST)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [0.979167, 0.0, 0.0])

    def test_unattested_adjacency_fails_crossing_passes_invented_refuses(self):
        tb = _taught([ACOMP, TEL])
        for toks in (["telescope", "north"], ["north", "the", "rings"]):
            validated, overlaps = _seq(tb, toks)
            self.assertFalse(validated, toks)
            self.assertEqual(overlaps[1:], [0.0] * (len(toks) - 1), toks)
        validated, overlaps = _seq(tb, TEL_NORTH.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 1.0, 1.0, 0.983871])
        validated, overlaps = _seq(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 0.984127, 0.95082, 0.983871])
        # An invented token has no stored pattern: existence, not
        # order, is what step 0 gates.
        validated, overlaps = _seq(tb, ["zebra", "shows", "north"])
        self.assertFalse(validated)
        self.assertEqual(overlaps, [0.0, 0.0, 0.983871])

    def test_order_is_enforced_by_search_and_substrate(self):
        tb = _taught([ACOMP, TEL])
        for prefix in ("rings shows", "north shows", "telescope north"):
            result = tb.predict_next(prefix)
            self.assertEqual(result["reason"], "unknown_prefix", prefix)
            self.assertFalse(result.get("validated"), prefix)
        gen = tb.generate(start_token="rings")
        self.assertEqual(gen["reason"], "unknown_start")
        self.assertEqual(gen["text"], "")

    def test_token_and_pair_link_entries_carry_expected_fields(self):
        tb = _taught([ACOMP, TEL])
        token_links = [e for e in tb.memory.pool.entries.values()
                       if "token" in e.content and "prev" not in e.content]
        self.assertEqual(len(token_links), 8)
        for entry in token_links:
            self.assertEqual(set(entry.content), {"speaker", "token", "text"})
        pair_links = [e for e in tb.memory.pool.entries.values()
                      if "prev" in e.content]
        self.assertEqual(len(pair_links), 8)
        for entry in pair_links:
            self.assertEqual(set(entry.content),
                             {"speaker", "prev", "token", "text"})

    def test_sequential_evidence_stores_nothing(self):
        tb = _taught([ACOMP, TEL])
        before = len(tb.memory.pool.entries)
        _seq(tb, REVERSED_TEL)
        self.assertEqual(len(tb.memory.pool.entries), before)


class TestPairSensitivityAcrossStates(unittest.TestCase):

    def test_wrong_order_fails_after_sleep(self):
        tb = _taught([ACOMP, TEL])
        tb.brain.sleep(cycles=1)
        validated, overlaps = _seq(tb, REVERSED_TEL)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0, 0.0])
        validated, overlaps = _seq(tb, NST)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [0.979167, 0.0, 0.0])
        validated, overlaps = _seq(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 0.984127, 0.95082, 0.983871])

    def test_wrong_order_fails_in_own_speech_blocked_state(self):
        tb = _taught([ACOMP, TEL])
        _own_many(tb)
        validated, overlaps = _seq(tb, REVERSED_TEL)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0, 0.0])
        validated, overlaps = _seq(tb, NST)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0])
        # Scoped start-pair gate (0.16.0): attested-start step 0 is
        # pair-scored here (a 1.0 -> 0.762712, the 1.0 -> 0.75);
        # non-start step 0s above keep token scoring. Verdicts and
        # every later step are unchanged.
        validated, overlaps = _seq(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [0.762712, 0.746032, 0.754098, 0.774194])
        validated, overlaps = _seq(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [0.75, 0.766667, 0.754098, 0.766667])

    def test_shared_and_disjoint_wrong_order(self):
        shared = _taught([COMP_THE, TEL])
        validated, overlaps = _seq(shared, REVERSED_TEL)
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0, 0.0])
        validated, overlaps = _seq(shared, TEL_NORTH.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 1.0, 1.0, 1.0])

        disjoint = _taught([TEL, ZEBRA])
        # Correct order measures the zebra line-start pair overlap
        # 0.983333 at step 0 (scoped start-pair gate, 0.16.0; was
        # the token-scored 0.978261); reversed order fails every
        # pair step.
        validated, overlaps = _seq(disjoint, ZEBRA.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [0.983333, 1.0, 1.0])
        validated, overlaps = _seq(disjoint, ["glow", "stripes", "zebra"])
        self.assertFalse(validated)
        self.assertEqual(overlaps, [1.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
