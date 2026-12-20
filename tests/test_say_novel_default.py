"""Tests for novel-first volunteering in ``say()`` (PR #16).

What is being proved, against the live brain (all sequences
probe-pinned on seed 42 before shipping, simulating the exact
implemented logic on fresh equivalent brains):

- distinct starts: the first two volunteerings speak the two
  validated crossings (``a compass shows rings``, then ``the
  telescope shows north``); once both are stored, the novel
  attempt refuses and the verbatim ``generate`` line returns;
- shared start: the successive volunteerings speak both shared-
  start crossings in the probed order;
- every fallback is unchanged: an over-12-token eligible pick is
  spoken whole with no generation attempt, and disjoint taught
  lines (no shared bridge token) fall back to the verbatim line
  exactly as before;
- a novel line spoken by ``say()`` is stored once as own speech,
  stays excluded from fragment sources, and survives sleep and a
  background-consolidation swap; sources never change;
- the ``NIBrain`` surface delegates the new default.

Honest boundary: crossings are still recombination over attested
transitions in hear()-taught lines with per-token pool codes --
not grammar or semantics. Cost note from the probe: an eligible
``say()`` now also pays the bounded ``generate_novel`` search
before any verbatim attempt (seed-42 x12 sequences: distinct
starts 82.5s vs 40.3s current, shared start 132.2s vs 40.9s,
disjoint 22.2s vs 15.8s per 6, on the 1-CPU dev machine), and
that search refuses on every eligible volunteering once the
crossings from a seed are exhausted. See ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMP = "a compass shows north"
CTHE = "the compass shows north"
TEL_NORTH = "the telescope shows north"
COMP_RINGS = "a compass shows rings"
CTHE_RINGS = "the compass shows rings"
ZEBRA = "zebra stripes glow"
LONG = "the quick brown fox jumps over the lazy dog near river bank today now"


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _own_count(tb, text):
    return sum(1 for m in tb._chat_memories()
               if m.content.get("text") == text
               and m.content.get("speaker") == tb.name)


def _own_texts(tb):
    return {m.content["text"] for m in tb._chat_memories()
            if m.content.get("speaker") == tb.name}


def _source_texts(tb):
    return [text for text, _tokens in tb._composition_sources()]


class TestSayNovelDefault(unittest.TestCase):

    def test_distinct_start_sequence_crosses_then_verbatim(self):
        # Probe seed-42 x12: crossings first, then (both stored)
        # the generate_novel refusal falls back to verbatim.
        tb = _taught([TEL, COMP])

        seq = [tb.say() for _ in range(4)]

        self.assertEqual(seq, [COMP_RINGS, TEL_NORTH, COMP, COMP])
        self.assertEqual(_own_count(tb, COMP_RINGS), 1)
        self.assertEqual(_own_count(tb, TEL_NORTH), 1)
        self.assertEqual(_own_count(tb, COMP), 2)
        self.assertEqual(_own_count(tb, TEL), 0)
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_shared_start_successive_crossings(self):
        # Probe seed-42 shared-start: pick CTHE crosses to
        # TEL_NORTH, next pick TEL crosses the other way.
        tb = _taught([TEL, CTHE])

        seq = [tb.say() for _ in range(2)]

        self.assertEqual(seq, [TEL_NORTH, CTHE_RINGS])
        self.assertEqual(_own_count(tb, TEL_NORTH), 1)
        self.assertEqual(_own_count(tb, CTHE_RINGS), 1)
        self.assertEqual(_source_texts(tb), [TEL, CTHE])

    def test_overlong_pick_spoken_whole(self):
        # Probe: with [TEL, LONG] taught, the seed-42 first pick
        # is the 14-token LONG; over the 12-token bound it is
        # spoken whole and nothing is generated from it.
        self.assertGreater(len(LONG.split()), 12)
        tb = _taught([TEL, LONG])

        self.assertEqual(tb.say(), LONG)
        self.assertEqual(_own_count(tb, LONG), 1)
        self.assertEqual(_own_texts(tb), {LONG})
        self.assertEqual(_source_texts(tb), [TEL, LONG])

    def test_disjoint_lines_fall_back_verbatim(self):
        # Probe: no shared bridge token, generate_novel refuses
        # no_novel_crossing and the sequence is byte-identical
        # to the pre-change say() sequence.
        tb = _taught([TEL, ZEBRA])

        seq = [tb.say() for _ in range(3)]

        self.assertEqual(seq, [ZEBRA, TEL, ZEBRA])
        self.assertEqual(_source_texts(tb), [TEL, ZEBRA])

    def test_novel_say_line_survives_sleep(self):
        tb = _taught([TEL, COMP])
        self.assertEqual(tb.say(), COMP_RINGS)

        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)

        # The stored crossing stays own speech (never a source).
        self.assertEqual(_own_count(tb, COMP_RINGS), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])
        self.assertIn(tb.say(), (TEL, COMP, TEL_NORTH, COMP_RINGS))

    def test_novel_say_line_survives_background_swap(self):
        tb = _taught([TEL, COMP])
        self.assertEqual(tb.say(), COMP_RINGS)

        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(120))

        turn = tb.respond("qxzvblorp")
        self.assertTrue(turn["swap"].get("applied"))

        self.assertEqual(_own_count(tb, COMP_RINGS), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])
        self.assertNotIn(COMP_RINGS, _source_texts(tb))

    def test_nibrain_say_delegates(self):
        brain = NIBrain()
        brain.hear(TEL)
        brain.hear(COMP)

        said = brain.say()

        self.assertIn(said, (TEL, COMP, TEL_NORTH, COMP_RINGS))
        tb = brain._talkable()
        self.assertEqual(_own_count(tb, said), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])


if __name__ == "__main__":
    unittest.main()
