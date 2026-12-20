"""Tests for generation-driven volunteering in ``say()``.

What is being proved, against the live brain:

- when the weighted spontaneous pick is an eligible hear()-taught
  source, ``say()`` first tries the existing ``generate_novel()``
  seeded with the pick's first token and speaks a validated
  never-stored crossing when one exists, otherwise the line built
  stepwise by the existing ``generate()`` from the same seed
  (pool drive counters move, the result is stored once as own
  speech with repeats allowed, and eligible sources are unchanged
  -- own speech never becomes a fragment source);
- the shared-start semantics since PR #16: a pick sharing its
  start token with another taught line surfaces a validated
  crossing from that seed (not the greedy earlier line
  ``generate(seed)`` / ``say_generated(seed)`` surface) until the
  crossings from that seed are exhausted, after which the greedy
  verbatim line returns (probe: seed-42 sequences pinned below);
- every refusal / ineligible case falls back to the whole picked
  utterance unchanged: empty brain, single source, a generation
  refusal forced by an unreachable threshold, an own novel line,
  and a ``respond()`` prompt pick (prompt hygiene: the prompt is
  volunteered whole, never generated from, and never a source);
- the path survives sleep and a background-consolidation swap,
  the ``NIBrain`` surface delegates it, and the proven
  ``respond`` recall / ``respond`` composed / ``say_composed`` /
  ``say_generated`` paths are byte-identical on fresh brains.

Honest boundary: generation is still greedy stepwise following
over attested transitions in hear()-taught lines, with per-token
pool codes -- not grammar or semantics. See ni/conversation.py.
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


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _own_count(tb, text):
    return sum(1 for m in tb._chat_memories()
               if m.content.get("text") == text
               and m.content.get("speaker") == tb.name)


def _source_texts(tb):
    return [text for text, _tokens in tb._composition_sources()]


class TestSayGeneration(unittest.TestCase):

    def test_say_generates_stepwise_from_pick_seed(self):
        # Seed-42 probe: the first weighted pick is COMP; novel-
        # first say() crosses from its seed "a" to COMP_RINGS
        # instead of reproducing COMP verbatim.
        tb = _taught([TEL, COMP])
        drives_before = tb.memory.pool.drive_spikes_total

        said = tb.say()

        self.assertEqual(said, COMP_RINGS)
        # The verbatim machinery itself is unchanged.
        self.assertEqual(tb.generate("a")["text"], COMP)
        self.assertGreater(tb.memory.pool.drive_spikes_total,
                           drives_before)
        # Stored once as own speech; sources unchanged (own speech
        # is excluded from fragment sources).
        self.assertEqual(_own_count(tb, COMP_RINGS), 1)
        self.assertEqual(_own_count(tb, COMP), 0)
        self.assertEqual(_source_texts(tb), [TEL, COMP])

        # Repeats are allowed (unlike once-only say_generated):
        # the second pick is TEL (probe), and from seed "the" the
        # other crossing TEL_NORTH is spoken and stored once.
        again = tb.say()
        self.assertEqual(again, TEL_NORTH)
        self.assertEqual(_own_count(tb, TEL_NORTH), 1)

    def test_say_shared_start_surfaces_novel_crossing(self):
        # Seed-42 probe: the first weighted pick is CTHE, but both
        # lines start with "the", so the novel attempt from that
        # seed crosses to TEL_NORTH -- this supersedes the PR #12
        # pinning of the greedy TEL collapse. The verbatim
        # machinery itself still surfaces TEL from the same seed.
        tb = _taught([TEL, CTHE])

        said = tb.say()

        self.assertEqual(said, TEL_NORTH)
        self.assertEqual(tb.generate("the")["text"], TEL)
        self.assertEqual(_own_count(tb, TEL_NORTH), 1)
        self.assertEqual(_own_count(tb, TEL), 0)
        self.assertEqual(_own_count(tb, CTHE), 0)
        self.assertEqual(_source_texts(tb), [TEL, CTHE])

    def test_say_single_source_falls_back_whole(self):
        tb = TalkableBrain(seed=1)
        tb.hear("my favourite colour is blue")

        # Too few sources for generation: whole pick, unchanged.
        self.assertEqual(tb.say(), "my favourite colour is blue")
        self.assertEqual(_own_count(tb, "my favourite colour is blue"), 1)

    def test_say_empty_brain_is_silence(self):
        self.assertEqual(TalkableBrain(seed=42).say(), "")

    def test_say_falls_back_when_generation_refuses(self):
        tb = _taught([TEL, COMP])
        pool = tb.memory.pool
        original = pool.completion_threshold
        pool.completion_threshold = 2.0  # no overlap can reach this
        try:
            refused = tb.generate("the")
            self.assertEqual(refused["mode"], "no_generation")

            # The eligible pick's stepwise generation refuses, so
            # say() falls back to the whole picked utterance.
            said = tb.say()
        finally:
            pool.completion_threshold = original

        self.assertIn(said, (TEL, COMP))
        self.assertEqual(_own_count(tb, said), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_say_prompt_pick_falls_back_and_sources_stay_clean(self):
        tb = _taught([TEL, COMP])
        first = tb.respond("the")
        self.assertEqual(first["mode"], "recall")

        # Probe: within ten volunteerings the flagged prompt "the"
        # itself is picked (first, in the novel-first sequence).
        # It is not an eligible source, so it is spoken whole --
        # never generated from -- proving prompt hygiene survives,
        # while eligible picks now surface the two crossings.
        said_seq = [tb.say() for _ in range(10)]

        self.assertIn("the", said_seq)
        self.assertTrue(all(s in (TEL, COMP, "the", TEL_NORTH,
                                  COMP_RINGS) for s in said_seq))
        self.assertGreaterEqual(_own_count(tb, "the"), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_say_after_sleep_still_generates(self):
        tb = _taught([TEL, COMP])
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)

        drives_before = tb.memory.pool.drive_spikes_total
        said = tb.say()

        self.assertIn(said, (TEL, COMP, TEL_NORTH, COMP_RINGS))
        self.assertGreater(tb.memory.pool.drive_spikes_total,
                           drives_before)
        self.assertEqual(_own_count(tb, said), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_say_after_background_swap_still_works(self):
        tb = _taught([TEL, COMP])
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(120))

        turn = tb.respond("qxzvblorp")
        self.assertTrue(turn["swap"].get("applied"))

        said = tb.say()
        self.assertIn(said, (TEL, COMP, TEL_NORTH, COMP_RINGS,
                             "qxzvblorp"))
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_nibrain_say_delegates(self):
        brain = NIBrain()
        brain.hear(TEL)
        brain.hear(COMP)

        for _ in range(3):
            self.assertIn(brain.say(), (TEL, COMP, TEL_NORTH,
                                        COMP_RINGS))

    def test_proven_paths_byte_identical_on_fresh_brains(self):
        # respond() composed reply unchanged.
        tb = _taught([TEL, CTHE])
        composed = tb.respond("the compass")
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertIsNone(composed["generated"])

        # respond() single-word recall unchanged.
        tb = _taught([TEL, COMP])
        recall = tb.respond("a")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], COMP)
        self.assertIsNone(recall["generated"])

        # say_composed unchanged.
        tb = _taught([TEL, CTHE])
        self.assertEqual(tb.say_composed("telescope"), TEL_NORTH)

        # say_generated unchanged, including once-only storage.
        tb = _taught([TEL, COMP])
        self.assertEqual(tb.say_generated("a"), COMP)
        self.assertEqual(tb.say_generated("a"), "")


if __name__ == "__main__":
    unittest.main()
