"""Longitudinal pins for the shipped scoped start-pair gate (0.16.0).

Probe-first, tests/docs only: zero behaviour change, version stays
0.16.0, thresholds 0.35 / 0.25 / 0.12 unchanged. PR #26 pinned the
scoped gate on fresh, one-sleep and own-speech-blocked canonical
brains; this file extends those pins longitudinally -- repeated
sleep cycles, longer respond()/say() sequences, generation after
own-speech accumulation, prompt-only and own-speech-only starts
after sleep, and background versioned consolidation (deterministic
snapshot+tail and the threaded swap). Exact overlaps are pinned in
the exact call order probed: pool drives are stateful, so values
below are sequence-order dependent, as in the earlier pin files.

Measured findings:

- Fresh distinct and disjoint-zebra brains: step-0 and every later
  overlap are identical after 1, 2 and 3 sleep cycles, and spoken
  lines/modes are unchanged at every cycle.
- Own-speech-blocked (30 own hears): step 0 stays pair-scored at
  a=0.762712 / the=0.75 across one sleep, but later pair steps
  degrade after that sleep (ACOMP compass 0.746032 -> 0.730159,
  shows 0.754098 -> 0.639344; TEL shows 0.754098 -> 0.557377) --
  still validated, still far above 0.35, generation unchanged.
- Prompt-only and own-speech-only zebra starts never become
  eligible line starts, fresh or after sleeps: the sequence stays
  refused ([0.673913, 0.0, 0.0] prompt token-scored,
  [0.361702, 0.0, 0.0] own token-scored -- the own step-0 token
  overlap is barely above 0.35, but both pair steps score 0.0)
  and generate("zebra") stays no_generation / unknown_start.
- respond("a") x24 fresh extends the PR #26 twelve-turn pin:
  turns 1-7 recall ACOMP, turn 8 generated_novel crossing,
  turns 9-10 recall ACOMP, turns 11-24 recall "a". NO drift vs
  PR #26. But a sleep inserted after turn 4 changes the spoken
  sequence: 12 recalls of ACOMP then recall "a" from turn 13 --
  the turn-8 crossing never fires. That is sleep consolidation
  changing longitudinal chat behaviour (pre-existing brain
  behaviour, unchanged by this chunk), pinned here exactly.
- say() x20 fresh extends the PR #26 ten-turn pin (first ten
  identical); a sleep after turn 5 leaves the spoken 20-turn
  sequence identical to fresh. After 20 says, verbatim generate
  still works, generate_novel refuses both seeds (every crossing
  already stored as own speech), and ACOMP sequential evidence
  is degraded but validated. The sleep-mid brain's step-1 overlap
  (0.571429) differs from the fresh brain's (0.698413) at the same
  spoken history length -- evidence, not speech, moved.
- Background consolidation: a deterministic snapshot taken before
  a taught zebra line, swapped in with that line replayed as tail,
  leaves ACOMP/TEL evidence at fresh values while the tail-taught
  zebra line validates at degraded overlaps
  [0.75, 0.786885, 0.766667] (vs [0.983333, 1.0, 1.0] when taught
  before consolidation); a second snapshot cycle changes neither.
  The threaded path (start, wait, next respond swaps) speaks the
  same lines and validates, with ACOMP later steps at 1.0 in this
  call order.

Still attested adjacency, not grammar or semantics; the bag gate
remains per-token, and a mid-line fragment is judged from its
second token on. Blocked repeated sleeps beyond one cycle are not
pinned here (each blocked sleep is expensive; repetition is pinned
on the fresh, disjoint, prompt-only and own-only brains above).
"""

import unittest

import ni
from ni.conversation import TalkableBrain
from ni.memory.versioned import (
    apply_snapshot,
    consolidate_snapshot,
    make_snapshot,
)

TEL = "the telescope shows rings"
ACOMP = "a compass shows north"
ZEBRA = "zebra stripes glow"

ACOMP_FRESH = [1.0, 0.984127, 0.95082, 0.983871]
TEL_FRESH = [1.0, 1.0, 1.0, 1.0]
FRAG_SHOWS_NORTH = [1.0, 0.983871]


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _own_many(tb, n=30):
    texts = [text for text, _tokens in tb._composition_sources()]
    for i in range(n):
        tb.hear(texts[i % len(texts)], speaker=tb.name)


def _overlaps(tb, toks):
    ev = tb._sequential_substrate_evidence(list(toks))
    return ev["validated"], [s["overlap"] for s in ev["steps"]]


class TestRepeatedSleepsFresh(unittest.TestCase):
    def test_fresh_distinct_stable_across_three_sleeps(self):
        self.assertEqual(ni.__version__, "0.16.0")
        tb = _taught([ACOMP, TEL])
        self.assertEqual(tb.memory.pool.completion_threshold, 0.35)
        self.assertEqual(tb.memory.pool.min_cue_overlap, 0.25)
        self.assertEqual(tb.memory.pool.propagation_threshold, 0.12)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, ACOMP_FRESH)
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, TEL_FRESH)
        validated, overlaps = _overlaps(tb, ["shows", "north"])
        self.assertTrue(validated)
        self.assertEqual(overlaps, FRAG_SHOWS_NORTH)
        for _cycle in (1, 2, 3):
            tb.brain.sleep(cycles=1)
            validated, overlaps = _overlaps(tb, ACOMP.split())
            self.assertTrue(validated)
            self.assertEqual(overlaps, ACOMP_FRESH)
            validated, overlaps = _overlaps(tb, TEL.split())
            self.assertTrue(validated)
            self.assertEqual(overlaps, TEL_FRESH)
            validated, overlaps = _overlaps(tb, ["shows", "north"])
            self.assertTrue(validated)
            self.assertEqual(overlaps, FRAG_SHOWS_NORTH)
            self.assertEqual(tb.generate("a")["text"], ACOMP)
            self.assertEqual(tb.generate("the")["text"], TEL)
            novel = tb.generate_novel("the")
            self.assertEqual((novel["mode"], novel["text"]),
                             ("generated_novel",
                              "the telescope shows north"))
            self.assertEqual(tb.predict_next("shows")["token"], "north")
            self.assertEqual(
                tb.predict_next("the telescope shows")["token"], "rings")

    def test_disjoint_zebra_stable_across_three_sleeps(self):
        tb = _taught([TEL, ZEBRA])
        validated, overlaps = _overlaps(tb, ZEBRA.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [0.983333, 1.0, 1.0])
        for _cycle in (1, 2, 3):
            tb.brain.sleep(cycles=1)
            validated, overlaps = _overlaps(tb, ZEBRA.split())
            self.assertTrue(validated)
            self.assertEqual(overlaps, [0.983333, 1.0, 1.0])
            self.assertEqual(tb.generate("zebra")["text"], ZEBRA)
            pred = tb.predict_next("zebra stripes")
            self.assertEqual((pred["mode"], pred["token"]),
                             ("prediction", "glow"))
            self.assertEqual(tb.predict_next("zebra stripes")["mode"],
                             "prediction")


class TestBlockedAcrossSleep(unittest.TestCase):
    def test_blocked_step0_stable_later_steps_degrade_one_sleep(self):
        tb = _taught([ACOMP, TEL])
        _own_many(tb, 30)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.762712, 0.746032, 0.754098, 0.774194])
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.75, 0.766667, 0.754098, 0.766667])

        tb.brain.sleep(cycles=1)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        # Step 0 pair-scored values are unchanged by the sleep;
        # the compass/shows pair steps degrade but stay validated.
        self.assertEqual(overlaps,
                         [0.762712, 0.730159, 0.639344, 0.774194])
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.75, 0.766667, 0.557377, 0.766667])
        self.assertEqual(tb.generate("a")["text"], ACOMP)
        self.assertEqual(tb.generate("the")["text"], TEL)
        novel = tb.generate_novel("the")
        self.assertEqual((novel["mode"], novel["text"]),
                         ("generated_novel",
                          "the telescope shows north"))
        novel = tb.generate_novel("a")
        self.assertEqual((novel["mode"], novel["text"]),
                         ("generated_novel", "a compass shows rings"))


class TestPromptOwnOnlyAfterSleeps(unittest.TestCase):
    def test_prompt_and_own_only_starts_stay_refused(self):
        for mode, step0 in (("prompt", 0.673913), ("own", 0.361702)):
            tb = _taught([ACOMP, TEL])
            if mode == "prompt":
                tb.respond(ZEBRA)
            else:
                tb.hear(ZEBRA, speaker=tb.name)
            starts = {toks[0] for _text, toks
                      in tb._composition_sources() if toks}
            self.assertNotIn("zebra", starts, mode)
            validated, overlaps = _overlaps(tb, ZEBRA.split())
            self.assertFalse(validated, mode)
            self.assertEqual(overlaps, [step0, 0.0, 0.0], mode)
            for _cycle in (1, 2):
                tb.brain.sleep(cycles=1)
                validated, overlaps = _overlaps(tb, ZEBRA.split())
                self.assertFalse(validated, mode)
                self.assertEqual(overlaps, [step0, 0.0, 0.0], mode)
                gen = tb.generate("zebra")
                self.assertEqual((gen["mode"], gen["reason"]),
                                 ("no_generation", "unknown_start"), mode)


class TestLongRespondSequences(unittest.TestCase):
    def test_respond_a_24_fresh_and_sleep_mid(self):
        expected_fresh = (
            [("recall", ACOMP)] * 7
            + [("generated_novel", "a compass shows rings")]
            + [("recall", ACOMP)] * 2
            + [("recall", "a")] * 14)
        tb = _taught([ACOMP, TEL])
        seq = []
        for _ in range(24):
            r = tb.respond("a")
            seq.append((r.get("mode"), r.get("text", "")))
        self.assertEqual(seq, expected_fresh)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.745763, 0.746032, 0.754098, 0.774194])

        # A sleep after turn 4 removes the turn-8 crossing: twelve
        # ACOMP recalls, then recall "a" from turn 13. No spoken
        # drift vs a code change is claimed -- this is sleep
        # consolidation acting mid-sequence, pinned as measured.
        tb = _taught([ACOMP, TEL])
        pre = []
        for _ in range(4):
            r = tb.respond("a")
            pre.append((r.get("mode"), r.get("text", "")))
        tb.brain.sleep(cycles=1)
        post = []
        for _ in range(20):
            r = tb.respond("a")
            post.append((r.get("mode"), r.get("text", "")))
        self.assertEqual(pre, [("recall", ACOMP)] * 4)
        self.assertEqual(post, [("recall", ACOMP)] * 8
                         + [("recall", "a")] * 12)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.745763, 0.746032, 0.754098, 0.774194])


class TestLongSaySequences(unittest.TestCase):
    def test_say_20_fresh_sleep_mid_and_after_accumulation(self):
        expected20 = [
            "the telescope shows north", "a compass shows rings",
            "the telescope shows rings", "the telescope shows rings",
            "the telescope shows rings", "the telescope shows rings",
            "the telescope shows rings", "a compass shows north",
            "a compass shows rings", "a compass shows north",
            "the telescope shows north", "the telescope shows rings",
            "a compass shows north", "the telescope shows north",
            "a compass shows north", "the telescope shows rings",
            "a compass shows rings", "a compass shows rings",
            "the telescope shows north", "a compass shows north",
        ]
        tb = _taught([ACOMP, TEL])
        self.assertEqual([tb.say() for _ in range(20)], expected20)
        novel_the = tb.generate_novel("the")
        novel_a = tb.generate_novel("a")
        self.assertEqual(tb.generate("a")["text"], ACOMP)
        self.assertEqual(tb.generate("the")["text"], TEL)
        self.assertEqual((novel_the["mode"], novel_the["text"],
                          novel_the["novel"]),
                         ("no_novel_generation", "", False))
        self.assertEqual((novel_a["mode"], novel_a["text"],
                          novel_a["novel"]),
                         ("no_novel_generation", "", False))
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.711864, 0.698413, 0.52459, 0.725806])
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.75, 0.766667, 0.754098, 0.766667])

        # Sleep after turn 5: spoken sequence identical to fresh,
        # but the ACOMP step-1 overlap after 20 says differs.
        tb = _taught([ACOMP, TEL])
        first5 = [tb.say() for _ in range(5)]
        tb.brain.sleep(cycles=1)
        next15 = [tb.say() for _ in range(15)]
        self.assertEqual(first5 + next15, expected20)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.711864, 0.571429, 0.52459, 0.725806])


class TestBackgroundConsolidationEdges(unittest.TestCase):
    def test_snapshot_tail_then_second_cycle(self):
        tb = _taught([ACOMP, TEL])
        snap = make_snapshot(tb.memory)
        tb.hear(ZEBRA)  # tail logged after the snapshot
        consolidate_snapshot(snap)
        result = apply_snapshot(tb.memory, snap)
        self.assertTrue(result["applied"])
        self.assertEqual(result["base_version"], 18)
        self.assertEqual(result["replayed_tail"], 7)
        self.assertEqual(result["versions"],
                         {"consolidated_up_to": 18, "logged": 25,
                          "pending": 7})
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, ACOMP_FRESH)
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, TEL_FRESH)
        # The tail-taught line validates at degraded overlaps: it
        # was encoded onto the already-consolidated pool on replay,
        # not consolidated itself.
        validated, overlaps = _overlaps(tb, ZEBRA.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [0.75, 0.786885, 0.766667])
        self.assertEqual(tb.generate("a")["text"], ACOMP)
        self.assertEqual(tb.generate("zebra")["text"], ZEBRA)
        novel = tb.generate_novel("the")
        self.assertEqual((novel["mode"], novel["text"]),
                         ("generated_novel",
                          "the telescope shows north"))
        self.assertEqual(tb.predict_next("shows")["token"], "north")
        self.assertEqual(tb.predict_next("zebra stripes")["token"],
                         "glow")

        snap2 = make_snapshot(tb.memory)
        consolidate_snapshot(snap2)
        result2 = apply_snapshot(tb.memory, snap2)
        self.assertEqual(result2["base_version"], 25)
        self.assertEqual(result2["replayed_tail"], 0)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, ACOMP_FRESH)
        validated, overlaps = _overlaps(tb, ZEBRA.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [0.75, 0.786885, 0.766667])
        self.assertEqual(tb.generate("zebra")["text"], ZEBRA)

    def test_threaded_background_swap_spoken_unchanged(self):
        tb = _taught([ACOMP, TEL])
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(timeout=300))
        r = tb.respond("a")  # swaps the finished snapshot in
        self.assertEqual((r["mode"], r["text"]), ("recall", ACOMP))
        self.assertEqual(tb.background_status()["applied_count"], 1)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 1.0, 1.0, 1.0])
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps, [1.0, 1.0, 0.803279, 1.0])
        self.assertEqual(tb.generate("a")["text"], ACOMP)
        novel = tb.generate_novel("the")
        self.assertEqual((novel["mode"], novel["text"]),
                         ("generated_novel",
                          "the telescope shows north"))
        self.assertEqual(tb.predict_next("shows")["token"], "north")



class TestBlockedSecondSleep(unittest.TestCase):
    def test_blocked_x30_two_single_sleep_cycles_stay_pinned(self):
        """Bounded reproduction of PR #27's unpinned blocked sleep-2 case.

        Keep the exact x30 own-speech state, but isolate this one
        canonical workload and call one consolidation cycle at a
        time. The previous monolithic x30 sleep-2 probe hit the
        600-second cap; this focused run checkpoints the intermediate
        state during investigation and pins only the two canonical
        lines after each cycle.
        """
        tb = _taught([ACOMP, TEL])
        _own_many(tb, 30)

        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.762712, 0.746032, 0.754098, 0.774194])
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.75, 0.766667, 0.754098, 0.766667])

        first = tb.brain.sleep(cycles=1)
        self.assertEqual(first["replayed_memories"], 168)
        self.assertEqual(first["pool"]["strengthenings"], 377090)
        self.assertEqual(first["pool"]["pruned_weights"], 0)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.762712, 0.730159, 0.639344, 0.774194])
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.75, 0.766667, 0.557377, 0.766667])

        second = tb.brain.sleep(cycles=1)
        self.assertEqual(second["replayed_memories"], 168)
        self.assertEqual(second["pool"]["strengthenings"], 377090)
        self.assertEqual(second["pool"]["pruned_weights"], 0)
        validated, overlaps = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.762712, 0.730159, 0.639344, 0.774194])
        validated, overlaps = _overlaps(tb, TEL.split())
        self.assertTrue(validated)
        self.assertEqual(overlaps,
                         [0.75, 0.766667, 0.557377, 0.766667])

if __name__ == "__main__":
    unittest.main()
