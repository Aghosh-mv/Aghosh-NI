"""Trigram/context-2 probe pins (tests/docs only, version stays 0.16.0).

Question: shipped pair evidence attests adjacency only. Can
context-2 (trigram) evidence separate wrong-context splices from
legitimate novel crossings without killing novelty?

Simulated trigram scoring (probe/test definition, nowhere shipped):
after the shipped hear() teaching, hypothetical entries
{"speaker", "prev2", "prev", "token", "text"} are stored probe-only
via memory.experience(emotional_weight=0.6), one per distinct triple
per taught line, with prev2 = tokens[i-2] ("" for i < 2) and
prev = tokens[i-1] ("" at i = 0). Scoring mirrors the shipped
_best_pair_overlap method with one exact field added: for each
candidate step, drive the cue {"prev2", "prev", "token"} through
pool.encode/drive_and_complete, then take the best live completion
overlap len(completed & pattern) / len(pattern) over entries whose
text is an eligible composition source. HARD score: only entries
matching prev2+prev+token exactly (0.0 if none). SOFT score: best
entry matching prev+token exactly, scored at its live overlap if
prev2 also matches, else overlap * (2/3). A sequence validates
under a score when every step is >= the unchanged 0.35 threshold.

Measured verdict (fresh and after 1 sleep, cycles=1): hard trigram
scores exactly 0.0 at every legitimate novel-crossing junction
(canonical crossings, fresh and sleep) -- their triples are
unattested by construction -- so a hard gate refuses exactly the
crossings generate_novel exists to produce (live monkeypatch pin
below: no_novel_crossing for both seeds, verbatim generate still
works). On a taught 4-line grid where every adjacent pair of all
16 slot recombinations is attested, the shipped pair gate passes
16/16, hard trigram passes exactly the 8 lines whose noun-value
triple was taught (junction 0.0 on the other 8), and soft passes
16/16. Hard trigram therefore separates attested triples from
unattested triples -- it cannot distinguish an incoherent splice
from a legitimate novel crossing, because both are unattested
triples and both score 0.0. Soft (2/3) preserves canonical
crossings (junction 0.54955/0.554113 fresh and after sleep) and
all canonical spoken lines in the monkeypatch pin, but it also
passes every grid splice (junction 0.488263/0.5), i.e. it adds no
discrimination over the pair gate at 0.35; used only as a ranking
it would reorder grid candidates (attested bundles soften to
>= 0.855263 minima, unattested junctions stay <= 0.554113) and
change shipped grid spoken lines, which is not proven safe. The
canonical-crossing (0.54955/0.554113) vs grid-splice (0.488263/0.5)
soft gap is a post-hoc ~0.05 margin on four junction values, not a
proven threshold. Decision: tests/docs only, zero code change,
version stays 0.16.0, thresholds 0.35/0.25/0.12 unchanged,
prompt/own-speech eligibility, PR #17 mirror semantics and PR #18
summation order untouched. The expensive blocked-x30 sleep-2 probe
was not redone (still cap-hit/unpinned, disclosed); blocked state
is untouched entirely in this chunk. Exact overlaps are pinned in
probed call order -- pool drives are stateful.
"""

import unittest

import ni
from ni.conversation import TalkableBrain, tokenize

THR = 0.35
ACOMP = "a compass shows north"
TEL = "the telescope shows rings"
TEL_NORTH = "the telescope shows north"
ACOMP_RINGS = "a compass shows rings"

GRID = ["a compass shows north clearly",
        "the telescope shows rings today",
        "a telescope shows rings clearly",
        "the compass shows north today"]
CANDS = [f"{d} {n} shows {v} {a}" for d in ["a", "the"]
         for n in ["compass", "telescope"] for v in ["north", "rings"]
         for a in ["clearly", "today"]]
GRID_HARD_PASS = [
    'a compass shows north clearly', 'a compass shows north today',
    'a telescope shows rings clearly', 'a telescope shows rings today',
    'the compass shows north clearly', 'the compass shows north today',
    'the telescope shows rings clearly',
    'the telescope shows rings today']

CASES = [
    ("ACOMP", ACOMP.split()),
    ("TEL", TEL.split()),
    ("TEL_NORTH", TEL_NORTH.split()),
    ("ACOMP_RINGS", ACOMP_RINGS.split()),
    ("REV_ACOMP", ["north", "shows", "compass", "a"]),
    ("REV_TEL", ["rings", "shows", "telescope", "the"]),
    ("UNATT[telescope,north]", ["telescope", "north"]),
    ("INVENTED[zebra,shows,north]", ["zebra", "shows", "north"]),
]

PAIR_EXPECTED = [
    (True, [1.0, 0.984127, 0.95082, 0.983871]),
    (True, [1.0, 1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0, 0.983871]),
    (True, [1.0, 0.984127, 0.95082, 1.0]),
    (False, [0.979167, 0.0, 0.0, 0.0]),
    (False, [1.0, 0.0, 0.0, 0.0]),
    (False, [1.0, 0.0]),
    (False, [0.0, 0.0, 0.983871]),
]

TRI_EXPECTED = [
    # (hard_ok, hard, soft_ok, soft)
    (True, [1.0, 1.0, 1.0, 1.0], True, [1.0, 1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0, 1.0], True, [1.0, 1.0, 1.0, 1.0]),
    (False, [1.0, 1.0, 1.0, 0.0], True, [1.0, 1.0, 1.0, 0.554113]),
    (False, [1.0, 1.0, 1.0, 0.0], True, [1.0, 1.0, 1.0, 0.54955]),
    (False, [0.0, 0.0, 0.0, 0.0], False, [0.0, 0.0, 0.0, 0.0]),
    (False, [0.0, 0.0, 0.0, 0.0], False, [0.0, 0.0, 0.0, 0.0]),
    (False, [0.0, 0.0], False, [0.0, 0.0]),
    (False, [0.0, 0.0, 0.0], False, [0.0, 0.0, 0.545455]),
]


def _taught(lines, trigram_add=False, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    if trigram_add:
        for ln in lines:
            toks = tokenize(ln)
            seen = set()
            for i, tok in enumerate(toks):
                prev2 = toks[i - 2] if i >= 2 else ""
                prev = toks[i - 1] if i >= 1 else ""
                if (prev2, prev, tok) in seen:
                    continue
                seen.add((prev2, prev, tok))
                tb.memory.experience(
                    {"speaker": "user", "prev2": prev2, "prev": prev,
                     "token": tok, "text": ln},
                    emotional_weight=0.6)
    return tb


def _pair_seq(tb, toks):
    ev = tb._sequential_substrate_evidence(list(toks))
    return ev["validated"], [s["overlap"] for s in ev["steps"]]


def _trigram_both(tb, toks):
    pool = tb.memory.pool
    eligible = {text for text, _t in tb._composition_sources()}
    hard, soft = [], []
    for i, tok in enumerate(toks):
        prev2 = toks[i - 2] if i >= 2 else ""
        prev = toks[i - 1] if i >= 1 else ""
        cue = {"prev2": prev2, "prev": prev, "token": tok}
        driven = pool.drive_and_complete(set(pool.encode(cue)))
        completed = driven["completed"]
        best_hard = 0.0
        best_soft = 0.0
        for entry in pool.entries.values():
            c = entry.content
            if "prev2" not in c or not entry.pattern:
                continue
            if c.get("text") not in eligible:
                continue
            if c.get("prev") != prev or c.get("token") != tok:
                continue
            ov = len(completed & set(entry.pattern)) / len(entry.pattern)
            if c.get("prev2") == prev2:
                if ov > best_hard:
                    best_hard = ov
                if ov > best_soft:
                    best_soft = ov
            else:
                s = ov * (2.0 / 3.0)
                if s > best_soft:
                    best_soft = s
        hard.append(round(best_hard, 6))
        soft.append(round(best_soft, 6))
    ok_h = bool(hard) and all(o >= THR for o in hard)
    ok_s = bool(soft) and all(o >= THR for o in soft)
    return ok_h, hard, ok_s, soft


class TestCanonicalFreshPairVsTrigram(unittest.TestCase):
    def test_fresh_pair_and_trigram_pins(self):
        # Shipped pair brain first, in probed case order.
        tb = _taught([ACOMP, TEL])
        stats = tb.memory.pool.get_stats()
        self.assertEqual(stats["patterns_stored"], 18)
        self.assertEqual(stats["recurrent_weights"], 20572)
        self.assertEqual(stats["drive_spikes"], 5421)
        for (name, toks), expected in zip(CASES, PAIR_EXPECTED):
            self.assertEqual(_pair_seq(tb, toks), expected, name)

        # Separate trigram-added brain (probe-only entries).
        tb3 = _taught([ACOMP, TEL], trigram_add=True)
        stats3 = tb3.memory.pool.get_stats()
        self.assertEqual(stats3["patterns_stored"], 26)
        self.assertEqual(stats3["recurrent_weights"], 30098)
        self.assertEqual(stats3["drive_spikes"], 7957)
        triples = sorted({
            (e.content.get("prev2"), e.content.get("prev"),
             e.content.get("token"))
            for e in tb3.memory.pool.entries.values()
            if "prev2" in e.content})
        self.assertEqual(triples, [
            ('', '', 'a'), ('', '', 'the'), ('', 'a', 'compass'),
            ('', 'the', 'telescope'), ('a', 'compass', 'shows'),
            ('compass', 'shows', 'north'),
            ('telescope', 'shows', 'rings'),
            ('the', 'telescope', 'shows')])
        for (name, toks), expected in zip(CASES, TRI_EXPECTED):
            self.assertEqual(_trigram_both(tb3, toks), expected, name)


class TestCanonicalSurvivesOneSleep(unittest.TestCase):
    def test_pair_and_trigram_identical_after_sleep(self):
        tb = _taught([ACOMP, TEL])
        slept = tb.brain.sleep(cycles=1)
        self.assertEqual(slept["replayed_memories"], 18)
        self.assertEqual(slept["pool"]["strengthenings"], 51260)
        for (name, toks), expected in zip(CASES, PAIR_EXPECTED):
            self.assertEqual(_pair_seq(tb, toks), expected, name)

        tb3 = _taught([ACOMP, TEL], trigram_add=True)
        slept3 = tb3.brain.sleep(cycles=1)
        self.assertEqual(slept3["replayed_memories"], 26)
        self.assertEqual(slept3["pool"]["strengthenings"], 96284)
        self.assertEqual(slept3["pool"]["pruned_weights"], 0)
        for (name, toks), expected in zip(CASES, TRI_EXPECTED):
            self.assertEqual(_trigram_both(tb3, toks), expected, name)


class TestGridPairPassesEveryRecombination(unittest.TestCase):
    def test_pair_gate_passes_all_16(self):
        tb = _taught(GRID)
        stats = tb.memory.pool.get_stats()
        self.assertEqual(stats["patterns_stored"], 44)
        self.assertEqual(stats["recurrent_weights"], 34536)
        self.assertEqual(stats["drive_spikes"], 13184)
        representative = {
            'a compass shows north clearly':
                [0.864407, 0.901639, 0.836066, 0.85, 0.822581],
            'a telescope shows north today':
                [0.864407, 0.777778, 0.806452, 0.85, 0.903226],
            'the telescope shows rings today':
                [0.887097, 0.816667, 0.806452, 0.844828, 0.854839],
        }
        passed = []
        for cand in CANDS:
            ok, ov = _pair_seq(tb, cand.split())
            if ok:
                passed.append(cand)
            if cand in representative:
                self.assertEqual(ov, representative[cand], cand)
        # Every adjacent pair of every recombination is attested
        # somewhere in the four taught lines, so the pair gate
        # cannot reject any of the 16 -- taught or novel alike.
        self.assertEqual(passed, CANDS)


class TestGridTrigramSplitsAttestedTriplesOnly(unittest.TestCase):
    def test_hard_passes_taught_bundles_soft_passes_all(self):
        tb = _taught(GRID, trigram_add=True)
        stats = tb.memory.pool.get_stats()
        self.assertEqual(stats["patterns_stored"], 64)
        self.assertEqual(stats["recurrent_weights"], 46562)
        self.assertEqual(stats["drive_spikes"], 19142)
        representative = {
            'a compass shows north clearly': (
                [0.90411, 0.921053, 0.902778, 0.92, 0.909091],
                [0.90411, 0.921053, 0.902778, 0.92, 0.909091]),
            'a compass shows rings clearly': (
                [0.90411, 0.921053, 0.902778, 0.0, 0.87013],
                [0.90411, 0.921053, 0.902778, 0.488263, 0.87013]),
            'the telescope shows north today': (
                [0.947368, 0.902778, 0.894737, 0.0, 1.0],
                [0.947368, 0.902778, 0.894737, 0.5, 1.0]),
        }
        hard_passed, soft_passed = [], []
        for cand in CANDS:
            ok_h, hard, ok_s, soft = _trigram_both(tb, cand.split())
            if ok_h:
                hard_passed.append(cand)
            if ok_s:
                soft_passed.append(cand)
            if cand in representative:
                exp_hard, exp_soft = representative[cand]
                self.assertEqual(hard, exp_hard, cand)
                self.assertEqual(soft, exp_soft, cand)
        # Hard trigram passes exactly the lines whose
        # (noun, shows, value) triple was taught, regardless of
        # determiner/adverb recombination; the other 8 junction
        # triples are unattested and score exactly 0.0. Soft
        # passes all 16, like the pair gate.
        self.assertEqual(hard_passed, GRID_HARD_PASS)
        self.assertEqual(soft_passed, CANDS)

        # Controls in probed order on the same brain.
        ok_h, hard, ok_s, soft = _trigram_both(
            tb, list(reversed(GRID[0].split())))
        self.assertEqual((ok_h, hard, ok_s, soft),
                         (False, [0.0] * 5, False, [0.0] * 5))
        ok_h, hard, ok_s, soft = _trigram_both(
            tb, "a zebra shows north clearly".split())
        self.assertEqual((ok_h, hard, ok_s, soft), (
            False, [0.90411, 0.0, 0.0, 0.0, 0.909091],
            False, [0.90411, 0.0, 0.0, 0.506667, 0.909091]))
        ok_h, hard, ok_s, soft = _trigram_both(
            tb, "compass a shows north clearly".split())
        self.assertEqual((ok_h, hard, ok_s, soft), (
            False, [0.0, 0.0, 0.0, 0.0, 0.909091],
            False, [0.0, 0.0, 0.0, 0.481481, 0.909091]))


def _patched_evidence(tb, mode):
    """Monkeypatch simulation: sequential evidence replaced by the
    simulated trigram hard/soft scores on a trigram-added brain.
    Only validated/steps overlaps drive the spoken outcome; the
    fake steps carry zeroed spike counts, so no spike totals are
    pinned from this simulation."""
    def fake(tokens):
        toks = list(tokens)
        _ok_h, hard, _ok_s, soft = _trigram_both(tb, toks)
        ovs = hard if mode == "hard" else soft
        steps = [{"position": i, "token": t,
                  "prev_token": (toks[i - 1] if i > 0 else None),
                  "drive_spikes": 0, "spiked_units": 0,
                  "cue_units": 0, "completed_units": 0,
                  "overlap": ovs[i], "validated": ovs[i] >= THR}
                 for i, t in enumerate(toks)]
        return {"validated": bool(steps) and all(
                    s["validated"] for s in steps),
                "steps": steps, "drive_spikes": 0,
                "threshold": THR, "candidates_tried": 1}
    return fake


class TestHardGateRefusesSoftPreservesSpoken(unittest.TestCase):
    def test_hard_refuses_crossings_soft_preserves_lines(self):
        hard_tb = _taught([ACOMP, TEL], trigram_add=True)
        hard_tb._sequential_substrate_evidence = _patched_evidence(
            hard_tb, "hard")
        for seed in ("the", "a"):
            r = hard_tb.generate_novel(seed)
            self.assertEqual(r["text"], "", seed)
            self.assertEqual(r["mode"], "no_novel_generation", seed)
            self.assertEqual(r["reason"], "no_novel_crossing", seed)
            self.assertFalse(r["novel"], seed)
        r = hard_tb.generate("the")
        self.assertEqual(r["text"], "the telescope shows rings")
        self.assertEqual(r["mode"], "generated")
        self.assertFalse(r["novel"])

        soft_tb = _taught([ACOMP, TEL], trigram_add=True)
        soft_tb._sequential_substrate_evidence = _patched_evidence(
            soft_tb, "soft")
        r = soft_tb.generate_novel("the")
        self.assertEqual(r["text"], "the telescope shows north")
        self.assertEqual(r["mode"], "generated_novel")
        self.assertTrue(r["novel"])
        r = soft_tb.generate_novel("a")
        self.assertEqual(r["text"], "a compass shows rings")
        self.assertEqual(r["mode"], "generated_novel")
        self.assertTrue(r["novel"])
        r = soft_tb.generate("the")
        self.assertEqual(r["text"], "the telescope shows rings")
        self.assertEqual(r["mode"], "generated")
        self.assertFalse(r["novel"])


class TestShippedThresholdsUnchanged(unittest.TestCase):
    def test_thresholds_and_version_pinned(self):
        self.assertEqual(ni.__version__, "0.16.0")
        tb = _taught([ACOMP, TEL])
        pool = tb.memory.pool
        self.assertEqual(pool.completion_threshold, 0.35)
        self.assertEqual(pool.min_cue_overlap, 0.25)
        self.assertEqual(pool.propagation_threshold, 0.12)
        ev = tb._sequential_substrate_evidence(ACOMP.split())
        self.assertEqual(ev["threshold"], 0.35)
        self.assertTrue(ev["validated"])
        self.assertEqual([s["overlap"] for s in ev["steps"]],
                         [1.0, 0.984127, 0.95082, 0.983871])


if __name__ == "__main__":
    unittest.main()
