"""Tests for fragment composition (compose / say_composed / composed replies).

What is being proved, against the live brain:

- ``compose()`` recombines learned fragments into a novel utterance
  that was never stored verbatim: teaching "the telescope shows
  rings" and "the compass shows north" yields "the telescope shows
  north" -- transitions attested by two distinct sources, novel
  against every stored chat text;
- a cue token is honoured (``compose("compass")`` contains compass);
- ``compose()`` is pure with respect to memory storage: it stores
  nothing (memory versions unchanged) and the chosen line is
  deterministic, while its substrate validation genuinely drives
  the unified pool (spike evidence in ``result["substrate"]``);
- ``say_composed()`` speaks the novel line and stores it as the
  brain's own speech, after which the same line (same cue) is never
  re-offered as novel, and the brain's own lines never become
  composition sources;
- honest limits return silence, not invention: empty brain, a
  single source line, disjoint lines with no shared bridge token,
  and unknown cues all yield no composition; a multi-token cue is
  a ``ValueError``;
- regressions: a single-word cue still recalls the whole utterance
  (mode="recall"), a stranger word never fakes a recall or a
  composition, an empty brain stays silent, and composition plus
  whole recall survive both sleep and a background-consolidation
  swap;
- the same surface works through ``NIBrain`` delegations.

This is fragment recombination over attested local transitions,
not grammar or semantics -- see ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMPASS = "the compass shows north"
TEL_NORTH = "the telescope shows north"
COMPASS_RINGS = "the compass shows rings"
TAUGHT = {TEL, COMPASS}


def _taught():
    tb = TalkableBrain(seed=42)
    tb.hear(TEL)
    tb.hear(COMPASS)
    return tb


class TestComposePure(unittest.TestCase):
    """Read-only composition proofs on one shared taught brain."""

    @classmethod
    def setUpClass(cls):
        cls.tb = _taught()

    def test_novel_combination_never_stored_verbatim(self):
        result = self.tb.compose()
        self.assertEqual(result["mode"], "composed")
        self.assertTrue(result["novel"])
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertNotIn(result["text"], TAUGHT)
        self.assertEqual(result["tokens"],
                         ["the", "telescope", "shows", "north"])
        # Provenance: both heard lines attest part of the novel line.
        self.assertEqual(result["sources"], [TEL, COMPASS])
        self.assertEqual(result["source_indexes"], [0, 1])

    def test_cue_token_is_included(self):
        tel = self.tb.compose("telescope")
        self.assertEqual(tel["text"], TEL_NORTH)
        self.assertIn("telescope", tel["tokens"])
        self.assertEqual(tel["cue_token"], "telescope")
        compass = self.tb.compose("compass")
        self.assertEqual(compass["text"], COMPASS_RINGS)
        self.assertIn("compass", compass["tokens"])
        self.assertNotIn(compass["text"], TAUGHT)

    def test_compose_is_pure_and_deterministic(self):
        before = self.tb.memory.memory_versions()
        first = self.tb.compose()
        second = self.tb.compose("telescope")
        self.assertEqual(self.tb.memory.memory_versions(), before)
        self.assertEqual(first["text"], TEL_NORTH)
        # The chosen line (and its deterministic substrate scores)
        # repeat exactly; raw spike counts are live measurements of
        # a spiking network and may differ between calls.
        again = self.tb.compose()
        for key in ("text", "mode", "tokens", "sources",
                    "source_indexes", "novel", "cue_token"):
            self.assertEqual(first[key], again[key])
        for key in ("token_overlaps", "min_token_overlap",
                    "mean_token_overlap", "cue_units",
                    "completed_units", "candidates_tried"):
            self.assertEqual(first["substrate"][key],
                             again["substrate"][key])
        self.assertGreater(first["substrate"]["drive_spikes"], 0)
        self.assertGreater(again["substrate"]["drive_spikes"], 0)
        tel_again = self.tb.compose("telescope")
        self.assertEqual(second["text"], tel_again["text"])
        self.assertEqual(second["tokens"], tel_again["tokens"])
        self.assertEqual(second["substrate"]["token_overlaps"],
                         tel_again["substrate"]["token_overlaps"])

    def test_unknown_cue_composes_nothing(self):
        result = self.tb.compose("qxzvblorp")
        self.assertEqual(result["text"], "")
        self.assertEqual(result["mode"], "no_composition")
        self.assertFalse(result["novel"])
        self.assertEqual(result["cue_token"], "qxzvblorp")

    def test_multi_token_cue_is_an_error(self):
        with self.assertRaises(ValueError):
            self.tb.compose("telescope shows")
        with self.assertRaises(ValueError):
            self.tb.compose("")
        with self.assertRaises(ValueError):
            self.tb.say_composed("telescope shows")


class TestComposeLimits(unittest.TestCase):
    def test_empty_brain_composes_nothing_and_stays_silent(self):
        tb = TalkableBrain(seed=1)
        self.assertEqual(tb.compose()["text"], "")
        self.assertEqual(tb.compose()["mode"], "no_composition")
        self.assertEqual(tb.compose("telescope")["text"], "")
        self.assertEqual(tb.say_composed(), "")
        self.assertEqual(tb.say(), "")

    def test_single_source_line_cannot_recompose(self):
        tb = TalkableBrain(seed=1)
        tb.hear(TEL)
        self.assertEqual(tb.compose()["text"], "")
        self.assertEqual(tb.say_composed("telescope"), "")

    def test_disjoint_lines_have_no_bridge_token(self):
        tb = TalkableBrain(seed=1)
        tb.hear("alpha lantern glows softly")
        tb.hear("beta compass points north")
        result = tb.compose()
        self.assertEqual(result["text"], "")
        self.assertEqual(result["mode"], "no_composition")
        self.assertFalse(result["novel"])


class TestSayComposed(unittest.TestCase):
    def test_say_composed_stores_own_and_never_reoffers_as_novel(self):
        tb = _taught()
        said = tb.say_composed("telescope")
        self.assertEqual(said, TEL_NORTH)
        self.assertNotIn(said, TAUGHT)
        own = [m.content["text"]
               for m in tb.memory.hippocampus.memories.values()
               if m.content.get("kind") == "chat"
               and m.content.get("speaker") == tb.name]
        self.assertIn(said, own)
        # Same cue: no further novel line hiding behind telescope.
        again = tb.compose("telescope")
        self.assertEqual(again["text"], "")
        self.assertFalse(again["novel"])
        # The brain's own line is not a source for the next novel line.
        other = tb.compose()
        self.assertEqual(other["text"], COMPASS_RINGS)
        self.assertEqual(other["sources"], [TEL, COMPASS])


class TestRespondModes(unittest.TestCase):
    def test_two_source_cues_compose_a_novel_reply(self):
        result = _taught().respond("telescope compass")
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertNotIn(result["text"], TAUGHT)
        self.assertNotEqual(result["text"], result["heard"])
        self.assertIsNotNone(result["composed"])
        self.assertEqual(result["composed"]["sources"], [TEL, COMPASS])
        self.assertEqual(result["composed"]["cue_tokens"],
                         ["telescope", "compass"])
        self.assertEqual(result["cue_token"], "telescope")
        self.assertIsNone(result["recalled"])

    def test_single_word_cue_still_recalls_whole_utterance(self):
        result = _taught().respond("telescope?")
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], TEL)
        self.assertEqual(result["cue_token"], "telescope")
        self.assertIsNone(result["composed"])

    def test_stranger_word_never_fakes_recall_or_composition(self):
        result = _taught().respond("qxzvblorp")
        self.assertNotEqual(result["mode"], "recall")
        self.assertNotEqual(result["mode"], "composed")
        self.assertIsNone(result["cue_token"])
        self.assertIsNone(result["composed"])
        self.assertIn(result["text"], TAUGHT)

    def test_empty_brain_respond_reports_no_memory(self):
        result = TalkableBrain().respond("hello anyone there")
        self.assertEqual(result["mode"], "no_memory")
        self.assertEqual(result["text"], "")
        self.assertIsNone(result["composed"])


class TestSleepAndBackgroundPersistence(unittest.TestCase):
    def test_sleep_keeps_compose_and_whole_recall(self):
        tb = _taught()
        before = tb.compose("compass")["text"]
        self.assertEqual(before, COMPASS_RINGS)
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)
        self.assertEqual(tb.compose("compass")["text"], before)
        after_sleep = tb.compose("compass")
        self.assertTrue(after_sleep["substrate"]["validated"])
        self.assertGreater(after_sleep["substrate"]["drive_spikes"], 0)
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)

    def test_background_swap_keeps_composition_sources(self):
        tb = _taught()
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(30))
        # A recall turn triggers the between-turns swap.
        result = tb.respond("telescope?")
        self.assertTrue(result["swap"]["applied"])
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], TEL)
        composed = tb.compose()
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertTrue(composed["substrate"]["validated"])
        self.assertGreater(composed["substrate"]["drive_spikes"], 0)
        self.assertEqual(composed["sources"], [TEL, COMPASS])


class TestBrainDelegation(unittest.TestCase):
    def test_nibrain_compose_surface(self):
        brain = NIBrain(name="direct_composer")
        self.assertEqual(brain.compose()["mode"], "no_composition")
        self.assertEqual(brain.say_composed(), "")
        brain.hear(TEL)
        brain.hear(COMPASS)
        composed = brain.compose("telescope")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertIn("telescope", composed["tokens"])
        said = brain.say_composed("compass")
        self.assertEqual(said, COMPASS_RINGS)
        self.assertEqual(brain.compose("compass")["text"], "")
        # say() volunteers from stored memory (a taught line or,
        # since PR #16, a validated crossing from its seed).
        self.assertIn(brain.say(), TAUGHT | {TEL_NORTH, COMPASS_RINGS})


if __name__ == "__main__":
    unittest.main()
