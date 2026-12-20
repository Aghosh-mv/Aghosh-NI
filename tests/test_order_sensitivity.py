"""Pins for substrate order-blindness (probe-first; no behaviour change).

PR #19 pinned one case: wrong-order attested tokens
``["north", "shows", "the"]`` overlap ``[1.0, 1.0, 1.0]`` per step.
This chunk probed whether any honest sequence-sensitive substrate
evidence could separate correct order from wrong order, across
fresh distinct-start, shared-start and disjoint brains, after
sleep, and in an own-speech-blocked state. Measured per-step
overlaps for correct verbatim lines, correct novel crossings,
wrong-order permutations and unattested adjacencies of attested
tokens, under the current per-token cue and under probe variants
(cumulative-bag cue, completed-set carryover cue, chained
carryover, pair-bag cue, source-coherent carryover overlap, and
sequential temporal spiking overlap):

- every attested token scores 1.0 per step in every order under
  every variant above, in every state probed (the lone exceptions
  are dips to 0.978261-0.978723 that also occur on correct lines,
  and the disjoint zebra line's known 0.978261 minimum); no
  variant separates the classes at any threshold that keeps
  proven correct lines validated;
- invented tokens still score 0.0 -- the substrate gates token
  existence/completion, not order.

Why, structurally (code-read and probe-confirmed): token-link
patterns are per-field winner sets for ``{"speaker", "token",
"text"}`` -- there is no position, previous-token or next-token
field to encode order into (pinned below). Hebbian learning
strengthens every pair inside a pattern symmetrically and pool
synapse plasticity is locked during readout, so completion
(``_propagate``) is a function of the cue *set* only: permuting
the sequence cannot change any completed set. Sequential
evidence drives each token's code alone, resetting the cue per
step, and the scored completed set deliberately ignores driven
spike state. The spiking network does carry temporal state
across steps (potentials, recently-spiked window), but the
temporal-spiking probe saturated at 1.0 in every order too.

The only route to substrate-carried order would be storing
transition/position-coded patterns, which rewrites what
``hear`` stores, global pool weights, sleep/background replay
and many pinned spike counters -- a redesign, not the smallest
change, and unsafe to verify landing-perfect here. So this
ships tests/docs only: order is enforced where it has always
been enforced, by attested contiguous transitions in candidate
search (``predict_next("rings shows")`` -> ``unknown_prefix``),
while substrate evidence honestly reports per-token completion
in whatever order it is driven. Version stays 0.14.1: no
behaviour or evidence shape changes.

Honest boundary unchanged: attested-transition recombination
with per-token pool codes, not grammar or semantics.
"""

import unittest

from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMP_THE = "the compass shows north"
ACOMP = "a compass shows north"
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


class TestSubstrateIsOrderBlind(unittest.TestCase):

    def test_wrong_order_attested_tokens_validate_per_token(self):
        tb = _taught([ACOMP, TEL])
        for toks in (REVERSED_TEL, NST, ["rings", "shows", "telescope", "the"]):
            validated, overlaps = _seq(tb, toks)
            self.assertTrue(validated, toks)
            self.assertEqual(overlaps, [1.0] * len(toks), toks)

    def test_unattested_adjacency_validates_but_invented_token_fails(self):
        tb = _taught([ACOMP, TEL])
        # Attested tokens in an unattested adjacency still complete.
        for toks in (["telescope", "north"], ["north", "the", "rings"]):
            validated, overlaps = _seq(tb, toks)
            self.assertTrue(validated, toks)
            self.assertEqual(overlaps, [1.0] * len(toks), toks)
        # An invented token has no stored pattern: existence, not
        # order, is what the substrate gates.
        validated, overlaps = _seq(tb, ["zebra", "shows", "north"])
        self.assertFalse(validated)
        self.assertEqual(overlaps, [0.0, 1.0, 1.0])

    def test_order_is_enforced_by_search_not_substrate(self):
        tb = _taught([ACOMP, TEL])
        for prefix in ("rings shows", "north shows", "telescope north"):
            result = tb.predict_next(prefix)
            self.assertEqual(result["reason"], "unknown_prefix", prefix)
            self.assertFalse(result.get("validated"), prefix)
        gen = tb.generate(start_token="rings")
        self.assertEqual(gen["reason"], "unknown_start")
        self.assertEqual(gen["text"], "")

    def test_token_link_entries_carry_no_order_field(self):
        tb = _taught([ACOMP, TEL])
        token_entries = [e for e in tb.memory.pool.entries.values()
                         if "token" in e.content]
        self.assertEqual(len(token_entries), 8)
        for entry in token_entries:
            self.assertEqual(set(entry.content), {"speaker", "token", "text"})

    def test_sequential_evidence_stores_nothing(self):
        tb = _taught([ACOMP, TEL])
        before = len(tb.memory.pool.entries)
        _seq(tb, REVERSED_TEL)
        self.assertEqual(len(tb.memory.pool.entries), before)


class TestOrderBlindAcrossStates(unittest.TestCase):

    def test_wrong_order_validates_after_sleep(self):
        tb = _taught([ACOMP, TEL])
        tb.brain.sleep(cycles=1)
        for toks in (REVERSED_TEL, NST):
            validated, overlaps = _seq(tb, toks)
            self.assertTrue(validated, toks)
            self.assertEqual(overlaps, [1.0] * len(toks), toks)

    def test_wrong_order_validates_in_own_speech_blocked_state(self):
        tb = _taught([ACOMP, TEL])
        _own_many(tb)
        for toks in (REVERSED_TEL, NST):
            validated, overlaps = _seq(tb, toks)
            self.assertTrue(validated, toks)
            self.assertEqual(overlaps, [1.0] * len(toks), toks)

    def test_shared_and_disjoint_wrong_order(self):
        shared = _taught([COMP_THE, TEL])
        validated, overlaps = _seq(shared, REVERSED_TEL)
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0] * 4)

        disjoint = _taught([TEL, ZEBRA])
        # Correct order measures the known zebra minimum 0.978261;
        # reversed order still validates (last step carries it).
        validated, overlaps = _seq(disjoint, ZEBRA.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [0.978261, 1.0, 1.0])
        validated, overlaps = _seq(disjoint, ["glow", "stripes", "zebra"])
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 1.0, 0.978261])


if __name__ == "__main__":
    unittest.main()
