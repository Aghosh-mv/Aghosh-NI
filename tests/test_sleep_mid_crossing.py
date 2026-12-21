"""Mechanism pins for the sleep-mid respond("a") crossing (0.16.0).

Probe-first, tests/docs only: zero behaviour change, version stays
0.16.0, thresholds 0.35 / 0.25 / 0.12 unchanged. PR #27 measured
that a sleep after turn 4 removes the fresh turn-8 novel crossing
in repeated respond("a") (12 ACOMP recalls, then recall "a" from
turn 13) and left the mechanism open. This file pins it, in the
call order probed (pool drives are stateful in their counters;
completion overlaps are deterministic given the pool weights):

- Fresh, pre-turn-8: the best pool completion for cue
  {"token": "a"} flips to the brain's OWN ACOMP token-link entry
  (raw overlap 0.875, after the user entry decays
  1.0 -> 0.956522 -> 0.913043 on turns 5-7). _recall_by_tokens
  filters own speech and pool recall returns only the single
  best entry, so recall is None and respond() reaches
  generate_novel, which crosses to "a compass shows rings".
- Sleep-mid (sleep after turn 4), pre-turn-8: the best completion
  stays the USER ACOMP token-link (raw 0.956522 at pre-turns 6, 7
  and 8 -- frozen by sleep replay strengthening: 46 patterns
  replayed, 118428 strengthenings, synapse count unchanged).
  The crossing candidate is still generated and substrate-
  validated when called directly (generate_novel succeeds,
  sequential CROSS overlaps validated), but respond() never
  reaches generation because recall wins. Mechanism (c) in the
  investigation brief: recall wins earlier; not (a) candidate
  gone, not (b) substrate failure.
- Sleep-position sweep (pure probe, 24 turns each; pinned here
  at k=0 and k=7): a sleep at ANY point before the crossing
  removes it -- k=0 (before any respond): 14 ACOMP recalls,
  "a" from turn 15; k=1,2: 13 recalls, "a" from 14; k=3,4: 12
  recalls, "a" from 13; k=5,6: 11 recalls, "a" from 12; k=7: 10
  recalls, "a" from 11 (same shift turn as fresh, no crossing);
  k=8 (after the crossing): crossing at 8 kept, "a" from 9.
  Doubling the k=4 sleep (cycles=2) gives the identical
  24-turn sequence to cycles=1 (12 recalls, "a" from 13).
  At k=0 the taught brain has 18 patterns, all distinct, and
  no prompts or own speech exist yet -- so replay-dedupe or
  prompt-exclusion "fixes" are provably no-ops there, yet the
  crossing is still absent: no minimal replay change can
  restore consistency without moving the canonical sleep
  evidence pins. Hence tests/docs only.

Judgment recorded with the design decision in the README: this
is acceptable consolidation behaviour, not a defect. Sleep
strengthens the user-taught pattern, so recall keeps answering
from user memory longer; the prompt "a" memory eventually wins
(the same endpoint as fresh), direct generation still crosses,
say() sleep-mid spoken lines are unchanged (PR #27), and
blocked-across-sleep evidence degrades but validates (PR #27).
The fresh turn-8 crossing is itself an emergent own-blocking
fallback, not a designed per-turn target.

Still attested adjacency, not grammar or semantics.
"""

import unittest

import ni
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
ACOMP = "a compass shows north"
CROSS = "a compass shows rings"


def _taught():
    tb = TalkableBrain(seed=42)
    tb.hear(ACOMP)
    tb.hear(TEL)
    return tb


def _overlaps(tb, toks):
    ev = tb._sequential_substrate_evidence(list(toks))
    return ev["validated"], [s["overlap"] for s in ev["steps"]]


def _respond_a(tb, n):
    seq = []
    for _ in range(n):
        r = tb.respond("a")
        seq.append((r.get("mode"), r.get("text", "")))
    return seq


class TestFreshTurnEightOwnBlocking(unittest.TestCase):
    def test_pre_turn8_best_is_own_recall_none_then_crosses(self):
        self.assertEqual(ni.__version__, "0.16.0")
        tb = _taught()
        self.assertEqual(tb.memory.pool.completion_threshold, 0.35)
        self.assertEqual(tb.memory.pool.min_cue_overlap, 0.25)
        self.assertEqual(tb.memory.pool.propagation_threshold, 0.12)
        self.assertEqual(_respond_a(tb, 5), [("recall", ACOMP)] * 5)
        # Pre-turn-6: user entry still best, already decaying.
        entry, raw, _c = tb.memory.pool_complete({"token": "a"})
        self.assertEqual(entry.content.get("speaker"), "user")
        self.assertEqual(entry.content.get("text"), ACOMP)
        self.assertEqual(raw, 0.9565217391304348)
        self.assertEqual(_respond_a(tb, 1), [("recall", ACOMP)])
        # Pre-turn-7: user entry decayed further.
        entry, raw, _c = tb.memory.pool_complete({"token": "a"})
        self.assertEqual(entry.content.get("speaker"), "user")
        self.assertEqual(raw, 0.9130434782608695)
        self.assertEqual(_respond_a(tb, 1), [("recall", ACOMP)])
        # Pre-turn-8: best completion is the brain's OWN token-link.
        entry, raw, _c = tb.memory.pool_complete({"token": "a"})
        self.assertEqual(entry.content.get("speaker"), tb.name)
        self.assertEqual(entry.content.get("text"), ACOMP)
        self.assertEqual(entry.content.get("token"), "a")
        self.assertEqual(raw, 0.875)
        # Pool recall returns only that single best (own) entry;
        # _recall_by_tokens filters own speech, so recall is None
        # and respond() falls through to generation.
        hit, _cue = tb._recall_by_tokens(["a"])
        self.assertIsNone(hit)
        validated, ov = _overlaps(tb, CROSS.split())
        self.assertTrue(validated)
        self.assertEqual(ov, [0.762712, 0.746032, 0.754098, 0.533333])
        validated, ov = _overlaps(tb, ACOMP.split())
        self.assertTrue(validated)
        self.assertEqual(ov, [0.762712, 0.746032, 0.754098, 0.774194])
        gn = tb.generate_novel("a", max_tokens=12)
        self.assertEqual((gn["mode"], gn["text"], gn["novel"]),
                         ("generated_novel", CROSS, True))
        g = tb.generate("a", max_tokens=12)
        self.assertEqual((g["mode"], g["text"]), ("generated", ACOMP))
        r = tb.respond("a")
        self.assertEqual((r["mode"], r["text"]),
                         ("generated_novel", CROSS))


class TestSleepMidRecallWinsAtTurn8(unittest.TestCase):
    def test_sleep_after4_user_best_frozen_crossing_generates_but_recall_wins(self):
        tb = _taught()
        self.assertEqual(_respond_a(tb, 4), [("recall", ACOMP)] * 4)
        pool = tb.memory.pool
        self.assertEqual(len(pool.patterns), 46)
        self.assertEqual(pool.pool_synapse_count(), 25720)
        self.assertEqual(pool.replay_strengthenings, 0)
        stats = tb.brain.sleep(cycles=1)
        self.assertEqual(stats["pool"]["replayed"], 46)
        self.assertEqual(stats["pool"]["strengthenings"], 118428)
        self.assertEqual(stats["pool"]["pruned_weights"], 0)
        self.assertEqual(len(pool.patterns), 46)
        self.assertEqual(pool.pool_synapse_count(), 25720)
        self.assertEqual(pool.replay_strengthenings, 118428)
        self.assertEqual(_respond_a(tb, 1), [("recall", ACOMP)])
        # Absolute pre-turn-6: user raw already frozen at the value
        # the probe measured at pre-turns 6, 7 and 8 alike.
        entry, raw, _c = tb.memory.pool_complete({"token": "a"})
        self.assertEqual(entry.content.get("speaker"), "user")
        self.assertEqual(raw, 0.9565217391304348)
        self.assertEqual(_respond_a(tb, 2), [("recall", ACOMP)] * 2)
        # Absolute pre-turn-8 now (turns 1-7 spoken).
        entry, raw, _c = tb.memory.pool_complete({"token": "a"})
        self.assertEqual(entry.content.get("speaker"), "user")
        self.assertEqual(entry.content.get("text"), ACOMP)
        self.assertEqual(entry.content.get("token"), "a")
        self.assertEqual(raw, 0.9565217391304348)
        self.assertIsNone(tb._multi_source_composition(["a"]))
        hit, _cue = tb._recall_by_tokens(["a"])
        self.assertIsNotNone(hit)
        self.assertEqual(hit.content.get("speaker"), "user")
        self.assertEqual(hit.content.get("text"), ACOMP)
        validated, ov = _overlaps(tb, CROSS.split())
        self.assertTrue(validated)
        self.assertEqual(ov, [0.762712, 0.746032, 0.754098, 0.766667])
        # The crossing candidate still generates and validates --
        # respond() simply never reaches generation (recall wins).
        gn = tb.generate_novel("a", max_tokens=12)
        self.assertEqual((gn["mode"], gn["text"], gn["novel"]),
                         ("generated_novel", CROSS, True))
        r = tb.respond("a")
        self.assertEqual((r["mode"], r["text"]), ("recall", ACOMP))
        # Turns 9-12 recall ACOMP, turn 13 recall "a" (PR #27 seq).
        self.assertEqual(_respond_a(tb, 4), [("recall", ACOMP)] * 4)
        self.assertEqual(_respond_a(tb, 1), [("recall", "a")])


class TestSleepPositionSweepPins(unittest.TestCase):
    def test_sleep_before_any_and_after7_remove_crossing(self):
        # k=0: sleep on the taught-only brain (18 distinct patterns,
        # no prompts, no own speech yet). Replay-dedupe and
        # prompt-exclusion would both be no-ops here, yet the
        # crossing still never fires in 24 probed turns.
        tb = _taught()
        pool = tb.memory.pool
        self.assertEqual(len(pool.patterns), 18)
        self.assertEqual(len(set(pool.patterns.values())), 18)
        tb.brain.sleep(cycles=1)
        seq = _respond_a(tb, 16)
        self.assertEqual(seq[:14], [("recall", ACOMP)] * 14)
        self.assertEqual(seq[14:], [("recall", "a")] * 2)
        self.assertNotIn("generated_novel", [m for m, _t in seq])
        self.assertNotIn(CROSS, tb._stored_chat_texts())
        gn = tb.generate_novel("a", max_tokens=12)
        self.assertEqual((gn["mode"], gn["text"], gn["novel"]),
                         ("generated_novel", CROSS, True))

        # k=7: sleep after turn 7 (the turn before the fresh
        # crossing). Turns 8-10 recall ACOMP again; "a" from 11,
        # the same shift turn as fresh, but no crossing fires.
        tb = _taught()
        self.assertEqual(_respond_a(tb, 7), [("recall", ACOMP)] * 7)
        tb.brain.sleep(cycles=1)
        seq = _respond_a(tb, 5)
        self.assertEqual(seq[:3], [("recall", ACOMP)] * 3)
        self.assertEqual(seq[3:], [("recall", "a")] * 2)
        self.assertNotIn(CROSS, tb._stored_chat_texts())


if __name__ == "__main__":
    unittest.main()
