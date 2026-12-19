"""Tests for generation-driven chat replies in ``respond()``.

What is being proved, against the live brain:

- the probed reachable state fires ``mode="generated"``: teach two
  lines with ``hear()``, let the brain volunteer its own lines many
  times with ``say()``, and pool completion for an attested-start
  cue lands on the brain's own speech -- which recall excludes --
  so composed and recall both fail while ``generate`` from the
  same start still validates. ``respond("the")`` then generates
  "the telescope shows rings" stepwise (and ``respond("a")``
  "a compass shows north"), with validated per-step substrate
  evidence, correct sources, and honest ``novel=False`` because
  the generated line reproduces a taught line verbatim;
- the candidate hypothesis that a single attested-start cue is
  too weak for recall in a *freshly* taught brain is refuted and
  stays refuted: ``respond("a")`` right after teaching still
  recalls whole, byte-identical to before, and the proven
  composed reply is unchanged too (``generated`` stays None on
  both paths);
- a stranger word with no attested start still falls through to
  the same spontaneous pick as before, an empty brain still
  stays silent (``no_memory``), and a too-few-sources brain
  falls through (its ``generate`` refusal drives nothing);
- a generated reply is stored once as the brain's own speech,
  excluded from future fragment sources, and the prompt turn
  stays flagged ``fragment_source=False`` (PR #10 hygiene);
- the path survives sleep and a background-consolidation swap,
  a repeated single-start conversation reaches it at the fifth
  "a" turn, and the ``NIBrain`` surface delegates it.

Honest boundary: generation is still greedy stepwise following
over attested transitions in hear()-taught lines, with per-token
pool codes -- not grammar or semantics. See ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMP = "a compass shows north"
COMPASS_THE = "the compass shows north"
TEL_NORTH = "the telescope shows north"


def _taught(seed=42):
    tb = TalkableBrain(seed=seed)
    tb.hear(TEL)
    tb.hear(COMP)
    return tb


def _taught_shared_start(seed=42):
    tb = TalkableBrain(seed=seed)
    tb.hear(TEL)
    tb.hear(COMPASS_THE)
    return tb


def _say_many(tb, n=30):
    """Let the brain volunteer its own lines n times.

    Each saying is stored as own speech, strengthening the
    brain-speaker side of every token-link pattern -- after this
    many sayings a start-token cue completes to own speech.
    """
    for _ in range(n):
        tb.say()


def _own_count(tb, text):
    return sum(1 for m in tb._chat_memories()
               if m.content.get("text") == text
               and m.content.get("speaker") == tb.name)


def _source_texts(tb):
    return [text for text, _tokens in tb._composition_sources()]


def _assert_generated_reply(case, tb, result, text, start, sources):
    case.assertEqual(result["mode"], "generated")
    case.assertEqual(result["text"], text)
    case.assertEqual(result["cue_token"], start)
    case.assertIsNone(result["recalled"])
    case.assertIsNone(result["composed"])
    generated = result["generated"]
    case.assertIsNotNone(generated)
    case.assertEqual(generated["mode"], "generated")
    case.assertEqual(generated["text"], text)
    case.assertEqual(generated["start_token"], start)
    case.assertEqual(generated["tokens"], text.split())
    case.assertEqual(generated["sources"], sources)
    case.assertFalse(generated["novel"])
    case.assertEqual(len(generated["steps"]),
                     len(generated["tokens"]) - 1)
    threshold = tb.memory.pool.completion_threshold
    for step in generated["steps"]:
        seq = step["substrate"]
        case.assertTrue(seq["validated"])
        case.assertEqual([s["token"] for s in seq["steps"]],
                         step["prefix_tokens"] + [step["token"]])
        case.assertTrue(all(s["validated"] for s in seq["steps"]))
        case.assertTrue(all(s["overlap"] >= threshold
                            for s in seq["steps"]))
        case.assertIn(step["token"], step["candidates"])


class TestGenerationReplies(unittest.TestCase):

    def test_generated_reply_fires_with_substrate_evidence(self):
        tb = _taught()
        _say_many(tb)
        own_before = _own_count(tb, TEL)

        result = tb.respond("the")

        _assert_generated_reply(self, tb, result, TEL, "the", [TEL])
        self.assertEqual(result["generated"]["source_indexes"], [0])

        # Stored once as the brain's own speech; prompt flagged
        # out of fragment sources; sources themselves unchanged.
        self.assertEqual(_own_count(tb, TEL), own_before + 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])
        prompt_mains = [m for m in tb._chat_memories()
                        if m.content.get("text") == "the"
                        and m.content.get("speaker") == "user"]
        self.assertEqual(len(prompt_mains), 1)
        self.assertIs(prompt_mains[0].content.get("fragment_source"),
                      False)

    def test_generated_reply_other_start_in_sequence(self):
        tb = _taught()
        _say_many(tb)

        first = tb.respond("the")
        _assert_generated_reply(self, tb, first, TEL, "the", [TEL])

        second = tb.respond("a")
        _assert_generated_reply(self, tb, second, COMP, "a", [COMP])
        self.assertEqual(second["generated"]["source_indexes"], [1])
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_repeat_single_start_turn_five_generates(self):
        tb = _taught()
        for _ in range(4):
            reply = tb.respond("a")
            self.assertEqual(reply["mode"], "recall")
            self.assertEqual(reply["text"], COMP)
            self.assertIsNone(reply["generated"])

        result = tb.respond("a")
        _assert_generated_reply(self, tb, result, COMP, "a", [COMP])

    def test_composed_and_recall_replies_unchanged(self):
        # Proven composed reply: byte-identical, no generation.
        tb = _taught_shared_start()
        composed = tb.respond("telescope compass")
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertEqual(composed["cue_token"], "telescope")
        self.assertIsNone(composed["generated"])
        self.assertIsNone(composed["recalled"])
        self.assertEqual(composed["composed"]["tokens"],
                         TEL_NORTH.split())
        self.assertEqual(composed["composed"]["sources"],
                         [TEL, COMPASS_THE])
        self.assertTrue(composed["composed"]["substrate"]["validated"])

        # Proven recall replies: byte-identical, no generation.
        # A freshly taught attested-start cue still recalls whole.
        tb = _taught()
        start_recall = tb.respond("a")
        self.assertEqual(start_recall["mode"], "recall")
        self.assertEqual(start_recall["text"], COMP)
        self.assertEqual(start_recall["cue_token"], "a")
        self.assertEqual(start_recall["recalled"],
                         {"speaker": "user", "text": COMP,
                          "cue_token": "a"})
        self.assertIsNone(start_recall["generated"])
        self.assertIsNone(start_recall["composed"])

        tb = _taught_shared_start()
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)
        self.assertEqual(recall["cue_token"], "telescope")
        self.assertEqual(recall["recalled"],
                         {"speaker": "user", "text": TEL,
                          "cue_token": "telescope"})
        self.assertIsNone(recall["generated"])

    def test_stranger_and_empty_brain_fall_through(self):
        tb = _taught()
        stranger = tb.respond("qxzvblorp")
        self.assertEqual(stranger["mode"], "spontaneous")
        self.assertEqual(stranger["text"], COMP)
        self.assertIsNone(stranger["cue_token"])
        self.assertIsNone(stranger["generated"])
        self.assertIsNone(stranger["composed"])
        self.assertIsNone(stranger["recalled"])

        empty = TalkableBrain(seed=42).respond("hello anyone there")
        self.assertEqual(empty["mode"], "no_memory")
        self.assertEqual(empty["text"], "")
        self.assertIsNone(empty["generated"])

    def test_too_few_sources_falls_through_driving_nothing(self):
        tb = TalkableBrain(seed=42)
        tb.hear(TEL)
        _say_many(tb, 20)

        # The refusal respond() relies on drives nothing.
        drives = tb.memory.pool.drive_spikes_total
        direct = tb.generate("the")
        self.assertEqual(direct["mode"], "no_generation")
        self.assertEqual(direct["reason"], "too_few_sources")
        self.assertEqual(tb.memory.pool.drive_spikes_total, drives)

        result = tb.respond("the")
        self.assertIsNone(result["generated"])
        self.assertEqual(result["mode"], "spontaneous")
        self.assertEqual(result["text"], TEL)

    def test_sleep_keeps_generated_reply(self):
        tb = _taught()
        _say_many(tb)
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)

        result = tb.respond("the")
        _assert_generated_reply(self, tb, result, TEL, "the", [TEL])

    def test_background_swap_keeps_generated_reply(self):
        tb = _taught()
        _say_many(tb)
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(120))

        result = tb.respond("the")
        self.assertTrue(result["swap"].get("applied"))
        _assert_generated_reply(self, tb, result, TEL, "the", [TEL])
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_nibrain_surface_generated_reply(self):
        brain = NIBrain()
        brain.hear(TEL)
        brain.hear(COMP)
        for _ in range(30):
            self.assertIn(brain.say(), (TEL, COMP))

        result = brain.respond("the")
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["text"], TEL)
        self.assertEqual(result["cue_token"], "the")
        generated = result["generated"]
        self.assertIsNotNone(generated)
        self.assertEqual(generated["mode"], "generated")
        self.assertEqual(generated["sources"], [TEL])
        self.assertTrue(all(s["substrate"]["validated"]
                            for s in generated["steps"]))


if __name__ == "__main__":
    unittest.main()
