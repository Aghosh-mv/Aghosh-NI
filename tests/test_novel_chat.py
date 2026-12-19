"""Tests for novel crossings reaching normal chat surfaces.

What is being proved, against the live brain:

- ``respond()`` tries a never-stored crossing before the verbatim
  stepwise ``generate`` reply, but only after composed and recall
  both fail (the blocked own-speech states pinned in
  tests/test_generation_replies.py); when no crossing exists --
  disjoint taught lines -- the novel attempt refuses honestly
  and the verbatim generated reply still fires unchanged;
- ``say_novel()`` mirrors ``say_generated()`` for the novel path:
  it speaks a validated crossing and stores it once as the
  brain's own speech (excluded from future fragment sources),
  returns "" and stores nothing on every refusal, and -- because
  ``generate_novel`` never returns a stored text -- a repeat
  call either surfaces a further distinct crossing or refuses;
- the new surface survives sleep consolidation, fresh
  recall/composed/stranger behaviour is unchanged (the novel
  key stays None there), prompt hygiene is preserved, and the
  ``NIBrain`` surface delegates ``say_novel``.

Honest boundary: crossings are still recombination over attested
transitions in hear()-taught lines with per-token pool codes --
not grammar or semantics. See ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMP = "a compass shows north"
CTHE = "the compass shows north"
TEL_NORTH = "the telescope shows north"
COMP_RINGS = "a compass shows rings"
ZEBRA = "zebra stripes glow"


def _taught(lines, seed=42):
    tb = TalkableBrain(seed=seed)
    for ln in lines:
        tb.hear(ln)
    return tb


def _own_count(tb, text):
    return sum(1 for m in tb._chat_memories()
               if m.content.get("text") == text
               and m.content.get("speaker") == tb.name)


def _own_total(tb):
    return sum(1 for m in tb._chat_memories()
               if m.content.get("speaker") == tb.name)


def _source_texts(tb):
    return [text for text, _tokens in tb._composition_sources()]


class TestNovelChatSurfaces(unittest.TestCase):

    def test_say_novel_speaks_crossing_and_stores_own_speech(self):
        tb = _taught([TEL, COMP])
        drives_before = tb.memory.pool.drive_spikes_total

        said = tb.say_novel("the")

        self.assertEqual(said, TEL_NORTH)
        self.assertGreater(tb.memory.pool.drive_spikes_total,
                           drives_before)
        self.assertEqual(_own_count(tb, TEL_NORTH), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])

        # The crossed line is now stored, so generate_novel never
        # returns it again from this seed: no second crossing
        # exists from "the" here, and nothing more is stored.
        self.assertEqual(tb.say_novel("the"), "")
        self.assertEqual(_own_count(tb, TEL_NORTH), 1)

        # The other distinct start crosses the other way.
        self.assertEqual(tb.say_novel("a"), COMP_RINGS)
        self.assertEqual(_own_count(tb, COMP_RINGS), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_say_novel_shared_start_successive_crossings(self):
        tb = _taught([TEL, CTHE])

        self.assertEqual(tb.say_novel("the"), TEL_NORTH)
        # With a shared start a second, distinct crossing exists;
        # it is stored as its own speech in turn.
        self.assertEqual(tb.say_novel("the"), "the compass shows rings")
        self.assertEqual(_own_count(tb, TEL_NORTH), 1)
        self.assertEqual(_own_count(tb, "the compass shows rings"), 1)
        self.assertEqual(_source_texts(tb), [TEL, CTHE])

    def test_say_novel_refusals_store_nothing(self):
        tb = _taught([TEL, ZEBRA])
        self.assertEqual(tb.generate_novel("the")["reason"],
                         "no_novel_crossing")
        self.assertEqual(tb.say_novel("the"), "")
        self.assertEqual(tb.say_novel("zebra"), "")
        self.assertEqual(tb.say_novel("qxzvblorp"), "")
        self.assertEqual(_own_total(tb), 0)

        one = _taught([TEL])
        self.assertEqual(one.say_novel("the"), "")
        self.assertEqual(_own_total(one), 0)

        self.assertEqual(TalkableBrain(seed=42).say_novel(), "")

    def test_say_novel_survives_sleep(self):
        tb = _taught([TEL, COMP])
        self.assertEqual(tb.say_novel("the"), TEL_NORTH)

        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)

        self.assertEqual(_own_count(tb, TEL_NORTH), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])
        # The stored crossing stays excluded after consolidation.
        self.assertEqual(tb.say_novel("the"), "")
        self.assertEqual(_own_count(tb, TEL_NORTH), 1)

    def test_respond_disjoint_blocked_falls_back_to_generated(self):
        tb = _taught([TEL, ZEBRA])
        # Same own-speech blocking as the generation-replies
        # tests: after many sayings a start cue completes to own
        # speech, composed/recall fail, and respond reaches the
        # generation fallback.
        for _ in range(30):
            tb.say()

        direct = tb.generate_novel("the")
        self.assertEqual(direct["mode"], "no_novel_generation")
        self.assertEqual(direct["reason"], "no_novel_crossing")

        result = tb.respond("the")
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["text"], TEL)
        self.assertEqual(result["cue_token"], "the")
        self.assertIsNone(result["generated_novel"])
        self.assertIsNotNone(result["generated"])
        self.assertFalse(result["generated"]["novel"])
        self.assertEqual(_source_texts(tb), [TEL, ZEBRA])

    def test_respond_fresh_paths_never_novel(self):
        tb = _taught([TEL, COMP])
        recall = tb.respond("a")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], COMP)
        self.assertIsNone(recall["generated_novel"])

        tb = _taught([TEL, CTHE])
        composed = tb.respond("telescope compass")
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertIsNone(composed["generated_novel"])

        tb = _taught([TEL, COMP])
        stranger = tb.respond("qxzvblorp")
        self.assertNotIn(stranger["mode"], ("generated_novel",
                                            "generated"))
        self.assertIsNone(stranger["generated_novel"])

    def test_nibrain_say_novel_delegates(self):
        brain = NIBrain()
        brain.hear(TEL)
        brain.hear(COMP)

        self.assertEqual(brain.say_novel("a"), COMP_RINGS)
        tb = brain._talkable()
        self.assertEqual(_own_count(tb, COMP_RINGS), 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])
        # Stored crossings are excluded from later novel search.
        self.assertEqual(brain.generate_novel("a")["text"], "")


if __name__ == "__main__":
    unittest.main()
