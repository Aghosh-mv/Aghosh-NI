"""Pins for the transition-coded storage probe (no behaviour change).

PR #20 showed substrate validation is order-blind with per-token
pool codes and named transition/position-coded storage as the only
honest route to substrate-carried order. This chunk probed that
route in simulation on canonical fresh brains (distinct-start,
shared-start and disjoint teach sets, after sleep, and in an
own-speech-blocked state):

- P1 (pair entries added alongside token links; cue
  ``{"prev", "token"}``; score the best stored pattern matching
  both fields) and P2 (same added storage; token-only cue; pair
  scoring) DO separate: every correctly attested step scores
  >= 0.95082 pair-cued / >= 0.540984 token-cued fresh and after
  sleep, while every wrong-order or unattested-adjacency step
  scores exactly 0.0 (no matching pair pattern exists) and
  invented tokens still refuse. In the own-speech-blocked state
  the separation persists with thinner margins (true minima
  0.770492 pair-cued / 0.52459 token-cued, recorded in the probe,
  not re-pinned here for lean-ness).
- But shipping it rewrites what ``hear()`` stores, with measured
  blast radius on a two-line distinct teach: patterns 10 -> 18,
  pool synapses 11304 -> 20572, teach drive spikes 3003 -> 5421,
  sleep replayed patterns 10 -> 18 and strengthenings
  21718 -> 51260. The unchanged per-token evidence on a
  pair-added brain is no longer exactly 1.0 everywhere (dips to
  0.978723 fresh, 0.711111 blocked), exactly the kind of pinned
  counter/overlap PR #17/#18/#19/#20/#21 verified, and the demos
  print those counters verbatim. Spoken lines on probed surfaces
  (compose/generate_novel/generate/predict/say/respond) stay
  identical, but the evidence numbers all move.
- The replacement variant (prev-coded token links instead of
  plain token links, same entry count) separates the same way
  pair-cued (true minima 0.983871 distinct) but collapses the
  one-word recall margin PR #21 pinned: cue ratios fall from
  16/47 = 0.340425... to 0.25-0.271186 -- exactly on the
  ``min_cue_overlap=0.25`` stranger-guard boundary for some
  tokens -- and shipped per-token overlaps fall from 1.0 to
  0.67-0.78. Rejected on margin safety.

So this ships tests/docs only: the shipped substrate stays
order-blind per token (PR #20 pins stand), the simulation above
is pinned here so a future storage redesign confronts its
measured margins and costs, and no code, default, version or
existing expectation changes. Honest boundary unchanged:
attested-transition recombination, not grammar or semantics;
pair-coded patterns would make the substrate gate attested
adjacency, still not meaning.
"""

import unittest

from ni.conversation import TalkableBrain, tokenize

TEL = "the telescope shows rings"
COMP_THE = "the compass shows north"
ACOMP = "a compass shows north"
ZEBRA = "zebra stripes glow"
TEL_NORTH = "the telescope shows north"
THE_RINGS = "the compass shows rings"
REVERSED_TEL = ["rings", "shows", "telescope", "the"]
THR = 0.35


def _pair_experiences(tb, speaker, text):
    toks = tokenize(text)
    for i, tok in enumerate(toks):
        prev = toks[i - 1] if i > 0 else ""
        tb.memory.experience(
            {"speaker": speaker, "prev": prev, "token": tok, "text": text},
            emotional_weight=0.6)


def _taught(lines, pair_add=False, replace=False, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        if replace:
            main = {"speaker": "user", "kind": "chat", "text": ln}
            perceived = tb.brain.perceive(main)
            if perceived.get("status") != "processed":
                tb.memory.experience(main, emotional_weight=0.6)
            toks = tokenize(ln)
            seen = set()
            for i, tok in enumerate(toks):
                prev = toks[i - 1] if i > 0 else ""
                if (prev, tok) in seen:
                    continue
                seen.add((prev, tok))
                tb.memory.experience(
                    {"speaker": "user", "prev": prev, "token": tok,
                     "text": ln}, emotional_weight=0.6)
        else:
            tb.hear(ln)
            if pair_add:
                _pair_experiences(tb, "user", ln)
    return tb


def _pair_seq(tb, toks, cue_mode):
    """Simulated pair-coded sequential evidence (probe scorer)."""
    pool = tb.memory.pool
    overlaps = []
    for i, tok in enumerate(toks):
        prev = toks[i - 1] if i > 0 else ""
        content = ({"prev": prev, "token": tok} if cue_mode == "pair"
                   else {"token": tok})
        driven = pool.drive_and_complete(set(pool.encode(content)))
        completed = driven["completed"]
        best = 0.0
        for entry in pool.entries.values():
            c = entry.content
            if c.get("token") != tok or c.get("prev") != prev:
                continue
            if not entry.pattern:
                continue
            ov = len(completed & set(entry.pattern)) / len(entry.pattern)
            if ov > best:
                best = ov
        overlaps.append(round(best, 6))
    return all(o >= THR for o in overlaps), overlaps


def _baseline_seq(tb, toks):
    ev = tb._sequential_substrate_evidence(list(toks))
    return ev["validated"], [s["overlap"] for s in ev["steps"]]


class TestShippedSubstrateUnchanged(unittest.TestCase):

    def test_wrong_order_still_validates_on_shipped_storage(self):
        tb = _taught([ACOMP, TEL])
        validated, overlaps = _baseline_seq(tb, REVERSED_TEL)
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 1.0, 1.0, 1.0])

    def test_no_pair_field_in_shipped_token_links(self):
        tb = _taught([ACOMP, TEL])
        token_entries = [e for e in tb.memory.pool.entries.values()
                         if "token" in e.content]
        self.assertEqual(len(token_entries), 8)
        for entry in token_entries:
            self.assertEqual(set(entry.content), {"speaker", "token", "text"})


class TestPairCodingSeparatesInSimulation(unittest.TestCase):

    def test_distinct_correct_passes_wrong_and_unattested_fail(self):
        tb = _taught([ACOMP, TEL], pair_add=True)
        for toks, min_true in [(ACOMP.split(), 0.95),
                               (TEL_NORTH.split(), 0.95)]:
            ok1, ov1 = _pair_seq(tb, toks, "pair")
            ok2, ov2 = _pair_seq(tb, toks, "token")
            self.assertTrue(ok1, toks)
            self.assertGreaterEqual(min(ov1), min_true, toks)
            self.assertTrue(ok2, toks)
            self.assertGreaterEqual(min(ov2), 0.54, toks)
        for toks in (REVERSED_TEL, ["telescope", "north"],
                     ["north", "the", "rings"]):
            for mode in ("pair", "token"):
                ok, ov = _pair_seq(tb, toks, mode)
                self.assertFalse(ok, (mode, toks))
                self.assertEqual(ov, [0.0] * len(toks), (mode, toks))
        ok, ov = _pair_seq(tb, ["zebra", "shows", "north"], "pair")
        self.assertFalse(ok)
        self.assertEqual(ov[0], 0.0)

    def test_shared_and_disjoint(self):
        shared = _taught([COMP_THE, TEL], pair_add=True)
        for toks in (COMP_THE.split(), THE_RINGS.split(), TEL_NORTH.split()):
            ok, ov = _pair_seq(shared, toks, "pair")
            self.assertTrue(ok, toks)
            self.assertGreaterEqual(min(ov), 0.98, toks)
        ok, ov = _pair_seq(shared, REVERSED_TEL, "pair")
        self.assertFalse(ok)
        self.assertEqual(ov, [0.0] * 4)

        disjoint = _taught([TEL, ZEBRA], pair_add=True)
        ok, ov = _pair_seq(disjoint, ZEBRA.split(), "pair")
        self.assertTrue(ok)
        self.assertGreaterEqual(min(ov), 0.98)
        ok, ov = _pair_seq(disjoint, ["glow", "stripes", "zebra"], "pair")
        self.assertFalse(ok)
        self.assertEqual(ov, [0.0, 0.0, 0.0])


class TestPairAdditionBlastRadius(unittest.TestCase):

    def test_teach_counters_and_baseline_overlap_dips(self):
        base = _taught([ACOMP, TEL])
        bstats = base.memory.pool.get_stats()
        self.assertEqual(bstats["patterns_stored"], 10)
        self.assertEqual(bstats["total_learned"], 10)
        self.assertEqual(bstats["recurrent_weights"], 11304)
        self.assertEqual(bstats["drive_spikes"], 3003)

        paired = _taught([ACOMP, TEL], pair_add=True)
        pstats = paired.memory.pool.get_stats()
        self.assertEqual(pstats["patterns_stored"], 18)
        self.assertEqual(pstats["total_learned"], 18)
        self.assertEqual(pstats["recurrent_weights"], 20572)
        self.assertEqual(pstats["drive_spikes"], 5421)

        # First shipped-evidence call on the pair-added brain: the
        # acmp "shows"/"north" steps no longer complete exactly.
        validated, overlaps = _baseline_seq(paired, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 0.978723, 1.0, 0.979167])

    def test_surface_lines_unchanged_but_spike_totals_move(self):
        base = _taught([ACOMP, TEL])
        bnovel = base.generate_novel("the")
        paired = _taught([ACOMP, TEL], pair_add=True)
        pnovel = paired.generate_novel("the")
        self.assertEqual(bnovel["mode"], "generated_novel")
        self.assertEqual(pnovel["mode"], "generated_novel")
        self.assertEqual(bnovel["text"], "the telescope shows north")
        self.assertEqual(pnovel["text"], bnovel["text"])
        self.assertNotEqual(pnovel["total_drive_spikes"],
                            bnovel["total_drive_spikes"])
        self.assertGreater(pnovel["total_drive_spikes"], 0)

    def test_sleep_replay_cost_grows_pair_separator_survives(self):
        tb = _taught([ACOMP, TEL], pair_add=True)
        slept = tb.brain.sleep(cycles=1)
        self.assertEqual(slept["replayed_memories"], 18)
        self.assertEqual(slept["pool"]["replayed"], 18)
        ok, ov = _pair_seq(tb, ACOMP.split(), "pair")
        self.assertTrue(ok)
        self.assertGreaterEqual(min(ov), 0.95)
        ok, ov = _pair_seq(tb, REVERSED_TEL, "pair")
        self.assertFalse(ok)
        self.assertEqual(ov, [0.0] * 4)


class TestReplacementVariantMargin(unittest.TestCase):

    def test_prev_coded_links_collapse_recall_margin(self):
        tb = _taught([ACOMP, TEL], replace=True)
        pool = tb.memory.pool
        ratios = {}
        for ln in (ACOMP, TEL):
            for tok in tokenize(ln):
                cue = set(pool.encode({"token": tok}))
                vals = [len(cue & set(e.pattern)) / len(e.pattern)
                        for e in pool.entries.values()
                        if e.content.get("token") == tok and e.pattern]
                ratios.setdefault(tok, max(vals))
        # PR #21 pinned 0.340425... for shipped links; replacement
        # patterns sit on/near the 0.25 guard boundary instead.
        self.assertEqual(min(ratios.values()), 0.25)
        self.assertLess(max(ratios.values()), 0.28)
        # Shipped per-token evidence on replacement storage is no
        # longer the pinned exact 1.0.
        validated, overlaps = _baseline_seq(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertTrue(all(o < 0.8 for o in overlaps), overlaps)
        # Pair-cued scoring on the same storage separates (probe).
        ok, ov = _pair_seq(tb, REVERSED_TEL, "pair")
        self.assertFalse(ok)
        self.assertEqual(ov, [0.0] * 4)


if __name__ == "__main__":
    unittest.main()
