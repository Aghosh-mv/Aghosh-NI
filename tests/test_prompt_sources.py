"""Tests for prompt-source hygiene of the fragment-source APIs.

What is being proved, against the live brain:

- incoming ``respond()`` turns are still stored and remembered
  (stored texts, one-word recall, sleep/background replay, novelty
  exclusion) but are no longer fragment sources: after teaching
  via ``hear()``, ``respond("telescope compass")`` still replies
  ``mode="composed"`` exactly as before, yet the prompt's
  telescope->compass transition never reaches ``compose`` (no junk
  "the telescope compass"), ``predict_next`` (no "compass"
  candidate after "telescope") or ``generate``;
- sequence nuance, pre-existing and unchanged: that exact composed
  reply is stored as the brain's own "the telescope shows north"
  line, and own lines are never re-offered as novel, so
  ``compose("telescope")`` right after it is honestly empty while
  the other crossing still composes; with the cue order reversed
  ("compass telescope") the telescope crossing itself remains
  provable after the prompt turn;
- a respond()-only statement does not fake the at-least-two-sources
  rule next to one taught line (``too_few_sources`` /
  ``no_composition``, driving nothing), stays recallable by a
  one-word cue, and the same text taught later via ``hear()`` does
  become a source;
- the brain's own composed speech stays excluded, sleep and a
  background swap + tail replay keep prompts excluded, and
  stranger/empty refusals plus the ``NIBrain`` surface behave.

Honest boundary unchanged: this is still fragment recombination
over attested transitions in hear()-taught lines, not grammar or
semantics. ``respond()`` turns are conversation memory, not
lessons. See ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMPASS = "the compass shows north"
TEL_NORTH = "the telescope shows north"
COMPASS_RINGS = "the compass shows rings"
JUNK_TEL_COMPASS = "the telescope compass"
JUNK_COMPASS_TEL = "the compass telescope"
ZEBRA = "zebra stripes glow"


def _taught(seed=42):
    tb = TalkableBrain(seed=seed)
    tb.hear(TEL)
    tb.hear(COMPASS)
    return tb


def _source_texts(tb):
    return [text for text, _tokens in tb._composition_sources()]


class TestPromptSourceHygiene(unittest.TestCase):

    def test_exact_prompt_preserved_but_never_a_fragment_source(self):
        tb = _taught()
        clean = tb.compose("telescope")
        self.assertEqual(clean["text"], TEL_NORTH)
        self.assertTrue(clean["novel"])

        result = tb.respond("telescope compass")
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertEqual(result["composed"]["sources"], [TEL, COMPASS])
        self.assertTrue(result["composed"]["substrate"]["validated"])

        # The prompt is remembered, flagged only on its main memory.
        self.assertEqual(_source_texts(tb), [TEL, COMPASS])
        self.assertIn("telescope compass", tb._stored_chat_texts())
        prompt_mains = [m for m in tb._chat_memories()
                        if m.content.get("text") == "telescope compass"
                        and m.content.get("speaker") == "user"]
        self.assertEqual(len(prompt_mains), 1)
        self.assertIs(prompt_mains[0].content.get("fragment_source"),
                      False)
        token_links = [m for m in tb.memory.hippocampus.memories.values()
                       if m.content.get("speaker") == "user"
                       and m.content.get("token") in ("telescope",
                                                      "compass")]
        self.assertTrue(token_links)
        self.assertTrue(all("fragment_source" not in m.content
                            for m in token_links))

        # Junk is gone. compose("telescope") is empty here only
        # because the composed reply above was stored as the
        # brain's own TEL_NORTH line, which by the pre-existing
        # own-line rule is never re-offered as novel.
        after = tb.compose("telescope")
        self.assertNotEqual(after["text"], JUNK_TEL_COMPASS)
        self.assertEqual(after["text"], "")
        self.assertEqual(after["mode"], "no_composition")

        # The other crossing still composes from taught sources,
        # and own speech stays excluded after saying it.
        crossing = tb.compose("compass")
        self.assertEqual(crossing["text"], COMPASS_RINGS)
        self.assertTrue(crossing["novel"])
        self.assertEqual(crossing["sources"], [TEL, COMPASS])
        self.assertEqual(tb.say_composed("compass"), COMPASS_RINGS)
        self.assertEqual(_source_texts(tb), [TEL, COMPASS])
        self.assertEqual(tb.compose("compass")["text"], "")

        # No prompt transition in prediction; proven lines unchanged.
        predicted = tb.predict_next("telescope")
        self.assertEqual(predicted["mode"], "prediction")
        self.assertEqual(predicted["token"], "shows")
        self.assertEqual([c["token"] for c in predicted["candidates"]],
                         ["shows"])
        self.assertEqual(predicted["sources"], [TEL])
        generated = tb.generate()
        self.assertEqual(generated["mode"], "generated")
        self.assertEqual(generated["text"], TEL)
        self.assertFalse(generated["novel"])
        self.assertEqual(generated["sources"], [TEL])

    def test_reversed_prompt_turn_leaves_telescope_crossing_provable(self):
        tb = _taught()
        result = tb.respond("compass telescope")
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], COMPASS_RINGS)
        self.assertEqual(_source_texts(tb), [TEL, COMPASS])
        self.assertIn("compass telescope", tb._stored_chat_texts())

        composed = tb.compose("telescope")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertTrue(composed["novel"])
        self.assertNotEqual(composed["text"], JUNK_TEL_COMPASS)
        self.assertNotEqual(composed["text"], JUNK_COMPASS_TEL)
        predicted = tb.predict_next("telescope")
        self.assertEqual([c["token"] for c in predicted["candidates"]],
                         ["shows"])

    def test_zebra_prompt_is_no_source_and_stranger_still_refuses(self):
        tb = _taught()
        before = tb.generate("zebra")
        self.assertEqual(before["mode"], "no_generation")
        self.assertEqual(before["reason"], "unknown_start")

        result = tb.respond(ZEBRA)
        self.assertEqual(result["mode"], "spontaneous")
        self.assertIn(result["text"], (TEL, COMPASS))
        self.assertIn(ZEBRA, tb._stored_chat_texts())
        self.assertEqual(_source_texts(tb), [TEL, COMPASS])

        drives = tb.memory.pool.drive_spikes_total
        generated = tb.generate("zebra")
        self.assertEqual(generated["mode"], "no_generation")
        self.assertEqual(generated["reason"], "unknown_start")
        self.assertEqual(generated["tokens"], [])
        self.assertEqual(generated["steps"], [])
        self.assertEqual(generated["sources"], [])
        predicted = tb.predict_next("zebra")
        self.assertEqual(predicted["mode"], "no_prediction")
        self.assertEqual(predicted["reason"], "unknown_prefix")
        self.assertEqual(predicted["candidates"], [])
        self.assertEqual(tb.memory.pool.drive_spikes_total, drives)

        stranger = tb.respond("qxzvblorp")
        self.assertNotIn(stranger["mode"], ("recall", "composed"))
        self.assertIsNone(stranger["cue_token"])
        self.assertIsNone(stranger.get("composed"))
        self.assertIn(stranger["text"], (TEL, COMPASS, ZEBRA))
        self.assertEqual(_source_texts(tb), [TEL, COMPASS])
        self.assertEqual(tb.compose("qxzvblorp")["mode"],
                         "no_composition")
        self.assertEqual(tb.predict_next("qxzvblorp")["reason"],
                         "unknown_prefix")
        self.assertEqual(tb.generate("qxzvblorp")["reason"],
                         "unknown_start")

    def test_one_taught_line_plus_prompt_still_too_few_sources(self):
        tb = TalkableBrain(seed=11)
        tb.hear(TEL)
        result = tb.respond("compass shows north")
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], TEL)
        self.assertEqual(_source_texts(tb), [TEL])
        self.assertIn("compass shows north", tb._stored_chat_texts())

        drives = tb.memory.pool.drive_spikes_total
        composed = tb.compose()
        self.assertEqual(composed["mode"], "no_composition")
        self.assertEqual(composed["text"], "")
        self.assertFalse(composed["novel"])
        predicted = tb.predict_next("the")
        self.assertEqual(predicted["mode"], "no_prediction")
        self.assertEqual(predicted["reason"], "too_few_sources")
        self.assertEqual(predicted["candidates"], [])
        generated = tb.generate()
        self.assertEqual(generated["mode"], "no_generation")
        self.assertEqual(generated["reason"], "too_few_sources")
        self.assertEqual(generated["tokens"], [])
        self.assertEqual(tb.memory.pool.drive_spikes_total, drives)

    def test_respond_statement_recall_preserved_then_hear_teaches(self):
        tb = TalkableBrain(seed=13)
        drives = tb.memory.pool.drive_spikes_total
        self.assertEqual(tb.compose()["mode"], "no_composition")
        self.assertEqual(tb.generate()["reason"], "too_few_sources")
        self.assertEqual(tb.predict_next("zebra")["reason"],
                         "too_few_sources")
        self.assertEqual(tb.memory.pool.drive_spikes_total, drives)

        result = tb.respond(ZEBRA)
        self.assertEqual(result["mode"], "no_memory")
        self.assertEqual(result["text"], "")
        self.assertEqual(tb._stored_chat_texts(), [ZEBRA])
        self.assertEqual(_source_texts(tb), [])

        for cue in ("zebra", "stripes"):
            reply = tb.respond(cue)
            self.assertEqual(reply["mode"], "recall")
            self.assertEqual(reply["text"], ZEBRA)
            self.assertEqual(reply["recalled"]["text"], ZEBRA)

        tb.hear(ZEBRA)
        self.assertEqual(_source_texts(tb), [ZEBRA])

    def test_sleep_keeps_prompts_excluded(self):
        tb = _taught(seed=23)
        tb.respond("telescope compass")
        tb.respond(ZEBRA)
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)
        self.assertEqual(_source_texts(tb), [TEL, COMPASS])
        self.assertIn("telescope compass", tb._stored_chat_texts())
        self.assertIn(ZEBRA, tb._stored_chat_texts())

        composed = tb.compose("compass")
        self.assertEqual(composed["text"], COMPASS_RINGS)
        self.assertTrue(composed["novel"])
        predicted = tb.predict_next("telescope")
        self.assertEqual([c["token"] for c in predicted["candidates"]],
                         ["shows"])
        generated = tb.generate("zebra")
        self.assertEqual(generated["mode"], "no_generation")
        self.assertEqual(generated["reason"], "unknown_start")
        self.assertEqual(generated["tokens"], [])

    def test_background_swap_and_tail_replay_keep_prompts_excluded(self):
        tb = _taught(seed=29)
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        prompt = tb.respond("telescope compass")
        self.assertEqual(prompt["mode"], "composed")
        self.assertEqual(prompt["text"], TEL_NORTH)
        self.assertTrue(tb.wait_background(30))

        cue = tb.respond("telescope?")
        self.assertTrue(cue["swap"].get("applied"))
        self.assertEqual(cue["mode"], "recall")
        self.assertEqual(cue["text"], TEL)
        self.assertEqual(_source_texts(tb), [TEL, COMPASS])
        self.assertIn("telescope compass", tb._stored_chat_texts())

        composed = tb.compose("compass")
        self.assertEqual(composed["text"], COMPASS_RINGS)
        predicted = tb.predict_next("telescope")
        self.assertEqual([c["token"] for c in predicted["candidates"]],
                         ["shows"])

    def test_nibrain_surface_prompt_hygiene(self):
        brain = NIBrain()
        brain.hear(TEL)
        brain.hear(COMPASS)
        result = brain.respond("compass telescope")
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], COMPASS_RINGS)

        composed = brain.compose("telescope")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertTrue(composed["novel"])
        predicted = brain.predict_next("telescope")
        self.assertEqual(predicted["token"], "shows")
        self.assertEqual([c["token"] for c in predicted["candidates"]],
                         ["shows"])

        brain.respond(ZEBRA)
        generated = brain.generate("zebra")
        self.assertEqual(generated["mode"], "no_generation")
        self.assertEqual(generated["reason"], "unknown_start")
        adapter = TalkableBrain(brain=brain)
        self.assertEqual(_source_texts(adapter), [TEL, COMPASS])
        self.assertIn(ZEBRA, adapter._stored_chat_texts())


if __name__ == "__main__":
    unittest.main()
