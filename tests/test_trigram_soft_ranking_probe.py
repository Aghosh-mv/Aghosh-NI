"""Soft trigram ranking generalisation probe (tests/docs only,
version stays 0.16.0).

Question: PR #29 (compass/telescope vocab) left a post-hoc ~0.05
soft gap between legitimate novel-crossing junctions (0.54955 /
0.554113) and grid-splice junctions (0.488263 / 0.5). Does that
margin generalise to held-out constructions, so a future scoped
soft-ranking gate could use it?

Held-out H1 constructions (fresh, seed 42, same simulated scoring
definition as PR #29 -- probe-only {prev2, prev, token} entries
stored after hear(), hard = best live overlap over exact
prev2+prev+token matches else 0.0, soft = overlap if prev2 matches
else overlap * (2/3), prev2 = "" before position 1, threshold
0.35 throughout):

- canonical 4-token: teach "this lantern glows amber" +
  "that mirror glows silver"; legitimate crossings swap only the
  value ("this lantern glows silver", "that mirror glows amber"),
  preserving every adjacent pair.
- grid 5-token: teach the 4 lines covering both (noun, value)
  bundles (lantern, amber) and (mirror, silver) with both
  determiners and both adverbs; all 16 slot recombinations have
  every adjacent pair attested.
- 3-token: teach "lantern glows amber" + "mirror glows silver".

Measured verdict: taught-vs-unattested soft junctions separate
widely on the grid (taught min 0.921053, unattested max 0.531532,
gap 0.389521), but that separation is trivial -- soft equals hard
when prev2 matches, so it only restates attested vs unattested
triples. The comparison that matters for a ranking gate --
legitimate crossings vs bad splices, both unattested triples --
collapses on held-out vocab: canonical crossing junctions are
0.533333 / 0.542222 and 3-token crossing junctions are
0.54955 / 0.542222, while grid unattested splice junctions span
0.5-0.531532. The nearest held-out crossing sits only 0.001801
above the grid splice maximum (vs the ~0.04955 PR #29 gap), i.e.
crossings and splices occupy the same ~0.50-0.55 soft band and any
threshold between them here is post-hoc and razor-thin across
different teach shapes. Recommendation: do not build a future
scoped soft-ranking gate on this margin alone.

Decision: tests/docs only, zero code change, version stays
0.16.0, thresholds 0.35/0.25/0.12 unchanged, prompt/own-speech
eligibility, PR #17 mirror semantics and PR #18 summation order
untouched. The expensive blocked-x30 sleep-2 probe was not redone
(still cap-hit/unpinned, disclosed); blocked state is untouched
entirely in this chunk. Exact overlaps are pinned in probed call
order -- pool drives are stateful.
"""

import unittest

import ni
from ni.conversation import TalkableBrain, tokenize

THR = 0.35

CANON = ["this lantern glows amber", "that mirror glows silver"]
CANON_CASES = [
    ("CORRECT_LANTERN", CANON[0].split()),
    ("CORRECT_MIRROR", CANON[1].split()),
    ("CROSS_THIS_LANTERN_SILVER", "this lantern glows silver".split()),
    ("CROSS_THAT_MIRROR_AMBER", "that mirror glows amber".split()),
    ("REV_LANTERN", list(reversed(CANON[0].split()))),
    ("UNATT_LANTERN_AMBER", ["lantern", "amber"]),
    ("INVENTED_PUMPKIN", "this pumpkin glows amber".split()),
]
CANON_PAIR_EXPECTED = [
    (True, [1.0, 1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0, 1.0]),
    (False, [1.0, 0.0, 0.0, 0.0]),
    (False, [1.0, 0.0]),
    (False, [1.0, 0.0, 0.0, 1.0]),
]
CANON_TRI_EXPECTED = [
    (True, [1.0, 1.0, 1.0, 1.0], True, [1.0, 1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0, 1.0], True, [1.0, 1.0, 1.0, 1.0]),
    (False, [1.0, 1.0, 1.0, 0.0], True, [1.0, 1.0, 1.0, 0.533333]),
    (False, [1.0, 1.0, 1.0, 0.0], True, [1.0, 1.0, 1.0, 0.542222]),
    (False, [0.0, 0.0, 0.0, 0.0], False, [0.0, 0.0, 0.0, 0.0]),
    (False, [0.0, 0.0], False, [0.0, 0.0]),
    (False, [1.0, 0.0, 0.0, 0.0], False, [1.0, 0.0, 0.0, 0.542222]),
]
CANON_TRIPLES = [
    ('', '', 'that'), ('', '', 'this'), ('', 'that', 'mirror'),
    ('', 'this', 'lantern'), ('lantern', 'glows', 'amber'),
    ('mirror', 'glows', 'silver'), ('that', 'mirror', 'glows'),
    ('this', 'lantern', 'glows')]

GRID = [
    "this lantern glows amber brightly",
    "that mirror glows silver softly",
    "that lantern glows amber softly",
    "this mirror glows silver brightly",
]
CANDS = [f"{d} {n} glows {v} {a}" for d in ["this", "that"]
         for n in ["lantern", "mirror"] for v in ["amber", "silver"]
         for a in ["brightly", "softly"]]
GRID_PAIR_EXPECTED = [
    [0.866667, 0.819672, 0.819672, 0.819672, 0.868852],
    [0.866667, 0.819672, 0.819672, 0.819672, 0.870968],
    [0.866667, 0.819672, 0.819672, 0.864407, 0.868852],
    [0.866667, 0.819672, 0.819672, 0.864407, 0.790323],
    [0.866667, 0.915254, 0.866667, 0.819672, 0.868852],
    [0.866667, 0.915254, 0.866667, 0.819672, 0.870968],
    [0.866667, 0.915254, 0.866667, 0.864407, 0.868852],
    [0.866667, 0.915254, 0.866667, 0.864407, 0.790323],
    [0.887097, 0.852459, 0.819672, 0.819672, 0.868852],
    [0.887097, 0.852459, 0.819672, 0.819672, 0.870968],
    [0.887097, 0.852459, 0.819672, 0.864407, 0.868852],
    [0.887097, 0.852459, 0.819672, 0.864407, 0.790323],
    [0.887097, 0.836066, 0.866667, 0.819672, 0.868852],
    [0.887097, 0.836066, 0.866667, 0.819672, 0.870968],
    [0.887097, 0.836066, 0.866667, 0.864407, 0.868852],
    [0.887097, 0.836066, 0.866667, 0.864407, 0.790323],
]
GRID_TRI_EXPECTED = [
    # (hard_ok, hard, soft_ok, soft), in CANDS order
    (True, [0.922078, 0.986667, 0.88, 0.921053, 0.929577],
     True, [0.922078, 0.986667, 0.88, 0.921053, 0.929577]),
    (True, [0.922078, 0.986667, 0.88, 0.921053, 1.0],
     True, [0.922078, 0.986667, 0.88, 0.921053, 1.0]),
    (False, [0.922078, 0.986667, 0.88, 0.0, 0.891892],
     True, [0.922078, 0.986667, 0.88, 0.531532, 0.891892]),
    (False, [0.922078, 0.986667, 0.88, 0.0, 0.935065],
     True, [0.922078, 0.986667, 0.88, 0.531532, 0.935065]),
    (False, [0.922078, 0.945205, 0.875, 0.0, 0.929577],
     True, [0.922078, 0.945205, 0.875, 0.5, 0.929577]),
    (False, [0.922078, 0.945205, 0.875, 0.0, 1.0],
     True, [0.922078, 0.945205, 0.875, 0.5, 1.0]),
    (True, [0.922078, 0.945205, 0.875, 1.0, 0.891892],
     True, [0.922078, 0.945205, 0.875, 1.0, 0.891892]),
    (True, [0.922078, 0.945205, 0.875, 1.0, 0.935065],
     True, [0.922078, 0.945205, 0.875, 1.0, 0.935065]),
    (True, [0.909091, 1.0, 0.883117, 0.921053, 0.929577],
     True, [0.909091, 1.0, 0.883117, 0.921053, 0.929577]),
    (True, [0.909091, 1.0, 0.883117, 0.921053, 1.0],
     True, [0.909091, 1.0, 0.883117, 0.921053, 1.0]),
    (False, [0.909091, 1.0, 0.883117, 0.0, 0.891892],
     True, [0.909091, 1.0, 0.883117, 0.531532, 0.891892]),
    (False, [0.909091, 1.0, 0.883117, 0.0, 0.935065],
     True, [0.909091, 1.0, 0.883117, 0.531532, 0.935065]),
    (False, [0.909091, 1.0, 0.933333, 0.0, 0.929577],
     True, [0.909091, 1.0, 0.933333, 0.5, 0.929577]),
    (False, [0.909091, 1.0, 0.933333, 0.0, 1.0],
     True, [0.909091, 1.0, 0.933333, 0.5, 1.0]),
    (True, [0.909091, 1.0, 0.933333, 1.0, 0.891892],
     True, [0.909091, 1.0, 0.933333, 1.0, 0.891892]),
    (True, [0.909091, 1.0, 0.933333, 1.0, 0.935065],
     True, [0.909091, 1.0, 0.933333, 1.0, 0.935065]),
]

THREE = ["lantern glows amber", "mirror glows silver"]
THREE_CASES = [
    ("CORRECT_LANTERN", THREE[0].split()),
    ("CORRECT_MIRROR", THREE[1].split()),
    ("CROSS_LANTERN_SILVER", "lantern glows silver".split()),
    ("CROSS_MIRROR_AMBER", "mirror glows amber".split()),
    ("REV_LANTERN", list(reversed(THREE[0].split()))),
    ("INVENTED_PUMPKIN", "pumpkin glows amber".split()),
]
THREE_PAIR_EXPECTED = [
    (True, [1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0]),
    (False, [1.0, 0.0, 0.0]),
    (False, [0.0, 0.0, 1.0]),
]
THREE_TRI_EXPECTED = [
    (True, [1.0, 1.0, 1.0], True, [1.0, 1.0, 1.0]),
    (True, [1.0, 1.0, 1.0], True, [1.0, 1.0, 1.0]),
    (False, [1.0, 1.0, 0.0], True, [1.0, 1.0, 0.54955]),
    (False, [1.0, 1.0, 0.0], True, [1.0, 1.0, 0.542222]),
    (False, [0.0, 0.0, 0.0], False, [0.0, 0.0, 0.0]),
    (False, [0.0, 0.0, 0.0], False, [0.0, 0.0, 0.542222]),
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


class TestCanonicalHeldOutFresh(unittest.TestCase):
    def test_fresh_pair_and_trigram_pins(self):
        tb = _taught(CANON)
        stats = tb.memory.pool.get_stats()
        self.assertEqual(stats["patterns_stored"], 18)
        self.assertEqual(stats["recurrent_weights"], 20114)
        self.assertEqual(stats["drive_spikes"], 5333)
        for (name, toks), expected in zip(CANON_CASES,
                                          CANON_PAIR_EXPECTED):
            self.assertEqual(_pair_seq(tb, toks), expected, name)

        tb3 = _taught(CANON, trigram_add=True)
        stats3 = tb3.memory.pool.get_stats()
        self.assertEqual(stats3["patterns_stored"], 26)
        self.assertEqual(stats3["recurrent_weights"], 30252)
        self.assertEqual(stats3["drive_spikes"], 7844)
        triples = sorted({
            (e.content.get("prev2"), e.content.get("prev"),
             e.content.get("token"))
            for e in tb3.memory.pool.entries.values()
            if "prev2" in e.content})
        self.assertEqual(triples, CANON_TRIPLES)
        for (name, toks), expected in zip(CANON_CASES,
                                          CANON_TRI_EXPECTED):
            self.assertEqual(_trigram_both(tb3, toks), expected, name)


class TestCanonicalHeldOutSleep(unittest.TestCase):
    def test_pair_and_trigram_identical_after_sleep(self):
        tb = _taught(CANON)
        slept = tb.brain.sleep(cycles=1)
        self.assertEqual(slept["replayed_memories"], 18)
        self.assertEqual(slept["pool"]["strengthenings"], 50646)
        self.assertEqual(slept["pool"]["pruned_weights"], 0)
        for (name, toks), expected in zip(CANON_CASES,
                                          CANON_PAIR_EXPECTED):
            self.assertEqual(_pair_seq(tb, toks), expected, name)

        tb3 = _taught(CANON, trigram_add=True)
        slept3 = tb3.brain.sleep(cycles=1)
        self.assertEqual(slept3["replayed_memories"], 26)
        self.assertEqual(slept3["pool"]["strengthenings"], 95212)
        self.assertEqual(slept3["pool"]["pruned_weights"], 0)
        for (name, toks), expected in zip(CANON_CASES,
                                          CANON_TRI_EXPECTED):
            self.assertEqual(_trigram_both(tb3, toks), expected, name)


class TestGridHeldOutPair(unittest.TestCase):
    def test_pair_gate_passes_all_16_with_exact_overlaps(self):
        tb = _taught(GRID)
        stats = tb.memory.pool.get_stats()
        self.assertEqual(stats["patterns_stored"], 44)
        self.assertEqual(stats["recurrent_weights"], 34244)
        self.assertEqual(stats["drive_spikes"], 13075)
        passed = []
        for cand, expected in zip(CANDS, GRID_PAIR_EXPECTED):
            ok, ov = _pair_seq(tb, cand.split())
            if ok:
                passed.append(cand)
            self.assertEqual(ov, expected, cand)
            self.assertTrue(ok, cand)
        self.assertEqual(passed, CANDS)


class TestGridHeldOutTrigram(unittest.TestCase):
    def test_hard_taught_only_soft_all_with_junction_groups(self):
        tb = _taught(GRID, trigram_add=True)
        stats = tb.memory.pool.get_stats()
        self.assertEqual(stats["patterns_stored"], 64)
        self.assertEqual(stats["recurrent_weights"], 48410)
        self.assertEqual(stats["drive_spikes"], 19178)
        taught_bundles = {("lantern", "amber"), ("mirror", "silver")}
        hard_passed, soft_passed = [], []
        taught_j, unatt_j = [], []
        for cand, expected in zip(CANDS, GRID_TRI_EXPECTED):
            toks = cand.split()
            result = _trigram_both(tb, toks)
            self.assertEqual(result, expected, cand)
            ok_h, _hard, ok_s, soft = result
            if ok_h:
                hard_passed.append(cand)
            if ok_s:
                soft_passed.append(cand)
            if (toks[1], toks[3]) in taught_bundles:
                taught_j.append(soft[3])
            else:
                unatt_j.append(soft[3])
        self.assertEqual(hard_passed, [
            'this lantern glows amber brightly',
            'this lantern glows amber softly',
            'this mirror glows silver brightly',
            'this mirror glows silver softly',
            'that lantern glows amber brightly',
            'that lantern glows amber softly',
            'that mirror glows silver brightly',
            'that mirror glows silver softly'])
        self.assertEqual(soft_passed, CANDS)
        self.assertEqual(sorted(taught_j),
                         [0.921053, 0.921053, 0.921053, 0.921053,
                          1.0, 1.0, 1.0, 1.0])
        self.assertEqual(sorted(unatt_j),
                         [0.5, 0.5, 0.5, 0.5,
                          0.531532, 0.531532, 0.531532, 0.531532])

        # Controls in probed order on the same brain.
        self.assertEqual(
            _trigram_both(tb, list(reversed(GRID[0].split()))),
            (False, [0.0] * 5, False, [0.0] * 5))
        self.assertEqual(
            _trigram_both(tb, "this pumpkin glows amber brightly".split()),
            (False, [0.922078, 0.0, 0.0, 0.0, 0.929577],
             False, [0.922078, 0.0, 0.0, 0.5, 0.929577]))
        self.assertEqual(
            _trigram_both(tb, "lantern amber".split()),
            (False, [0.0, 0.0], False, [0.0, 0.0]))


class TestThreeTokenHeldOut(unittest.TestCase):
    def test_fresh_pair_and_trigram_pins(self):
        tb = _taught(THREE)
        stats = tb.memory.pool.get_stats()
        self.assertEqual(stats["patterns_stored"], 14)
        self.assertEqual(stats["recurrent_weights"], 15770)
        self.assertEqual(stats["drive_spikes"], 4148)
        for (name, toks), expected in zip(THREE_CASES,
                                          THREE_PAIR_EXPECTED):
            self.assertEqual(_pair_seq(tb, toks), expected, name)

        tb3 = _taught(THREE, trigram_add=True)
        stats3 = tb3.memory.pool.get_stats()
        self.assertEqual(stats3["patterns_stored"], 20)
        self.assertEqual(stats3["recurrent_weights"], 22768)
        self.assertEqual(stats3["drive_spikes"], 5875)
        for (name, toks), expected in zip(THREE_CASES,
                                          THREE_TRI_EXPECTED):
            self.assertEqual(_trigram_both(tb3, toks), expected, name)


class TestSoftMarginCollapseAndThresholds(unittest.TestCase):
    def test_margin_collapses_and_thresholds_unchanged(self):
        self.assertEqual(ni.__version__, "0.16.0")
        tb = _taught(CANON)
        pool = tb.memory.pool
        self.assertEqual(pool.completion_threshold, 0.35)
        self.assertEqual(pool.min_cue_overlap, 0.25)
        self.assertEqual(pool.propagation_threshold, 0.12)
        # First probed pair call on this brain (canonical fresh
        # CORRECT_LANTERN, in probed order).
        ev = tb._sequential_substrate_evidence(CANON[0].split())
        self.assertEqual(ev["threshold"], 0.35)
        self.assertTrue(ev["validated"])
        self.assertEqual([s["overlap"] for s in ev["steps"]],
                         [1.0, 1.0, 1.0, 1.0])

        # Arithmetic on the pinned held-out junctions above (and
        # the PR #29 compass junctions): taught triples separate
        # trivially, crossings vs splices do not.
        taught_min, unatt_max = 0.921053, 0.531532
        self.assertEqual(round(taught_min - unatt_max, 6), 0.389521)
        canon_crossings = [0.533333, 0.542222]
        three_crossings = [0.54955, 0.542222]
        for junction in canon_crossings + three_crossings:
            self.assertGreaterEqual(junction, 0.35)
            self.assertLess(junction, taught_min)
        self.assertEqual(round(min(canon_crossings) - unatt_max, 6),
                         0.001801)
        self.assertEqual(round(max(canon_crossings) - unatt_max, 6),
                         0.01069)
        self.assertEqual(round(0.54955 - 0.5, 6), 0.04955)


if __name__ == "__main__":
    unittest.main()
