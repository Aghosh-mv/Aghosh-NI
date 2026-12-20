"""Tests for generation-driven chat replies in ``respond()``.

What is being proved, against the live brain:

- the probed reachable state now fires ``mode="generated_novel"``:
  teach two lines with ``hear()``, store them many times as the
  brain's own speech (``_own_many``: direct own-speech hearings,
  because ``say()`` now volunteers crossings first), and pool
  completion for an
  attested-start cue lands on the brain's own speech -- which
  recall excludes -- so composed and recall both fail. The novel
  fallback then crosses at the shared bridge token instead of
  repeating a taught line verbatim: ``respond("the")`` crosses
  "the telescope shows" -> "north" for "the telescope shows
  north", and ``respond("a")`` crosses at "shows" -> "rings" for
  "a compass shows rings", each with both substrate gates
  validated per step, correct sources, the crossing identified,
  and honest ``novel=True`` (the crossed line was never stored).
  This supersedes the PR #11 pinning of those same states as
  verbatim ``mode="generated"`` replies (``novel=False``): the
  fallback order tested here is novel crossing first, then the
  unchanged stepwise ``generate`` (see tests/test_novel_chat.py
  for the disjoint case where the crossing refuses and the
  verbatim generated reply still fires);
- the candidate hypothesis that a single attested-start cue is
  too weak for recall in a *freshly* taught brain is refuted and
  stays refuted: ``respond('a')`` right after teaching still
  recalls whole, byte-identical to before, and the proven
  composed reply is unchanged too (``generated`` and
  ``generated_novel`` stay None on both paths);
- a stranger word with no attested start still falls through to
  the same spontaneous pick as before, an empty brain still
  stays silent (``no_memory``), and a too-few-sources brain
  falls through (both ``generate`` and ``generate_novel``
  refusals drive nothing);
- a novel reply is stored once as the brain's own speech,
  excluded from future fragment sources, and the prompt turn
  stays flagged ``fragment_source=False`` (PR #10 hygiene);
- the path survives sleep and a background-consolidation swap,
  a repeated single-start conversation reaches it at the eighth
  "a" turn, and the ``NIBrain`` surface delegates it. (Re-derived
  pin, pair-coded storage 0.15.0: eligible user lines now also
  store pair patterns, which answer a token cue too, so the
  user completion stays ahead of own speech for seven recall
  turns instead of four; the crossing line, sources and both
  substrate gates at the flip are unchanged.)

Honest boundary: following attested transitions in hear()-taught
lines, with per-token bag codes and pair-coded sequential steps
after the first -- not grammar or semantics.
See ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMP = "a compass shows north"
COMPASS_THE = "the compass shows north"
TEL_NORTH = "the telescope shows north"
COMP_RINGS = "a compass shows rings"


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


def _own_many(tb, n=30):
    """Store the taught lines n times as the brain's own speech.

    Each hearing is the storage ``say()`` performs for a spoken
    line (``hear`` with the brain as speaker), strengthening the
    brain-speaker side of every token-link pattern -- after this
    many hearings a start-token cue completes to own speech.
    Done directly for the verbatim taught lines because ``say()``
    now prefers a novel crossing: volunteering 30 times would
    store both crossings and ``respond()`` could then only reply
    verbatim, which is not the blocked state these tests probe
    (probe-verified: direct own-hear repetitions still fire the
    novel reply for both start cues).
    """
    texts = [text for text, _tokens in tb._composition_sources()]
    for i in range(n):
        tb.hear(texts[i % len(texts)], speaker=tb.name)


def _own_count(tb, text):
    return sum(1 for m in tb._chat_memories()
               if m.content.get("text") == text
               and m.content.get("speaker") == tb.name)


def _source_texts(tb):
    return [text for text, _tokens in tb._composition_sources()]


def _assert_novel_reply(case, tb, result, text, start, sources):
    case.assertEqual(result["mode"], "generated_novel")
    case.assertEqual(result["text"], text)
    case.assertEqual(result["cue_token"], start)
    case.assertIsNone(result["recalled"])
    case.assertIsNone(result["composed"])
    case.assertIsNone(result["generated"])
    novel = result["generated_novel"]
    case.assertIsNotNone(novel)
    case.assertEqual(novel["mode"], "generated_novel")
    case.assertEqual(novel["text"], text)
    case.assertEqual(novel["start_token"], start)
    case.assertEqual(novel["tokens"], text.split())
    case.assertEqual(novel["sources"], sources)
    case.assertTrue(novel["novel"])
    case.assertEqual(len(novel["steps"]),
                     len(novel["tokens"]) - 1)
    crossing = novel["crossing"]
    case.assertIsNotNone(crossing)
    case.assertEqual(crossing["bridge_token"], "shows")
    case.assertEqual(crossing["step_index"],
                     len(novel["tokens"]) - 2)
    substrate = novel["substrate"]
    case.assertTrue(substrate["validated"])
    case.assertTrue(substrate["bag_validated"])
    case.assertTrue(substrate["sequential"]["validated"])
    threshold = tb.memory.pool.completion_threshold
    for step in novel["steps"]:
        seq = step["substrate"]
        case.assertTrue(seq["validated"])
        case.assertEqual([s["token"] for s in seq["steps"]],
                         step["prefix_tokens"] + [step["token"]])
        case.assertTrue(all(s["validated"] for s in seq["steps"]))
        case.assertTrue(all(s["overlap"] >= threshold
                            for s in seq["steps"]))
        case.assertIn(step["token"], step["candidates"])


class TestGenerationReplies(unittest.TestCase):

    def test_novel_reply_fires_with_substrate_evidence(self):
        tb = _taught()
        _own_many(tb)
        own_before = _own_count(tb, TEL_NORTH)

        result = tb.respond("the")

        _assert_novel_reply(self, tb, result, TEL_NORTH, "the",
                            [TEL, COMP])
        self.assertEqual(
            result["generated_novel"]["source_indexes"], [0, 1])

        # Stored once as the brain's own speech; prompt flagged
        # out of fragment sources; sources themselves unchanged.
        self.assertEqual(_own_count(tb, TEL_NORTH), own_before + 1)
        self.assertEqual(_source_texts(tb), [TEL, COMP])
        prompt_mains = [m for m in tb._chat_memories()
                        if m.content.get("text") == "the"
                        and m.content.get("speaker") == "user"]
        self.assertEqual(len(prompt_mains), 1)
        self.assertIs(prompt_mains[0].content.get("fragment_source"),
                      False)

    def test_novel_reply_other_start_in_sequence(self):
        tb = _taught()
        _own_many(tb)

        first = tb.respond("the")
        _assert_novel_reply(self, tb, first, TEL_NORTH, "the",
                            [TEL, COMP])

        second = tb.respond("a")
        _assert_novel_reply(self, tb, second, COMP_RINGS, "a",
                            [COMP, TEL])
        self.assertEqual(
            second["generated_novel"]["source_indexes"], [1, 0])
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_repeat_single_start_turn_eight_crosses(self):
        # Re-derived timing pin (0.15.0 pair-coded storage):
        # turns 1-7 recall COMP verbatim, turn 8 crosses. Before
        # pair storage the flip was at turn 5 (four recalls);
        # measured on this seed after the storage change.
        tb = _taught()
        for _ in range(7):
            reply = tb.respond("a")
            self.assertEqual(reply["mode"], "recall")
            self.assertEqual(reply["text"], COMP)
            self.assertIsNone(reply["generated"])
            self.assertIsNone(reply["generated_novel"])

        result = tb.respond("a")
        _assert_novel_reply(self, tb, result, COMP_RINGS, "a",
                            [COMP, TEL])
        self.assertEqual(
            result["generated_novel"]["source_indexes"], [1, 0])

    def test_composed_and_recall_replies_unchanged(self):
        # Proven composed reply: byte-identical, no generation.
        tb = _taught_shared_start()
        composed = tb.respond("telescope compass")
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertEqual(composed["cue_token"], "telescope")
        self.assertIsNone(composed["generated"])
        self.assertIsNone(composed["generated_novel"])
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
        self.assertIsNone(start_recall["generated_novel"])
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
        self.assertIsNone(recall["generated_novel"])

    def test_stranger_and_empty_brain_fall_through(self):
        tb = _taught()
        stranger = tb.respond("qxzvblorp")
        self.assertEqual(stranger["mode"], "spontaneous")
        self.assertEqual(stranger["text"], COMP)
        self.assertIsNone(stranger["cue_token"])
        self.assertIsNone(stranger["generated"])
        self.assertIsNone(stranger["generated_novel"])
        self.assertIsNone(stranger["composed"])
        self.assertIsNone(stranger["recalled"])

        empty = TalkableBrain(seed=42).respond("hello anyone there")
        self.assertEqual(empty["mode"], "no_memory")
        self.assertEqual(empty["text"], "")
        self.assertIsNone(empty["generated"])
        self.assertIsNone(empty["generated_novel"])

    def test_too_few_sources_falls_through_driving_nothing(self):
        tb = TalkableBrain(seed=42)
        tb.hear(TEL)
        _own_many(tb, 20)

        # The refusals respond() relies on drive nothing.
        drives = tb.memory.pool.drive_spikes_total
        direct = tb.generate("the")
        self.assertEqual(direct["mode"], "no_generation")
        self.assertEqual(direct["reason"], "too_few_sources")
        self.assertEqual(tb.memory.pool.drive_spikes_total, drives)

        drives = tb.memory.pool.drive_spikes_total
        direct_novel = tb.generate_novel("the")
        self.assertEqual(direct_novel["mode"], "no_novel_generation")
        self.assertEqual(direct_novel["reason"], "too_few_sources")
        self.assertEqual(tb.memory.pool.drive_spikes_total, drives)

        result = tb.respond("the")
        self.assertIsNone(result["generated"])
        self.assertIsNone(result["generated_novel"])
        self.assertEqual(result["mode"], "spontaneous")
        self.assertEqual(result["text"], TEL)

    def test_sleep_keeps_novel_reply(self):
        tb = _taught()
        _own_many(tb)
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)

        result = tb.respond("the")
        _assert_novel_reply(self, tb, result, TEL_NORTH, "the",
                            [TEL, COMP])

    def test_background_swap_keeps_novel_reply(self):
        tb = _taught()
        _own_many(tb)
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(120))

        result = tb.respond("the")
        self.assertTrue(result["swap"].get("applied"))
        _assert_novel_reply(self, tb, result, TEL_NORTH, "the",
                            [TEL, COMP])
        self.assertEqual(_source_texts(tb), [TEL, COMP])

    def test_nibrain_surface_novel_reply(self):
        brain = NIBrain()
        brain.hear(TEL)
        brain.hear(COMP)
        # Blocked setup via direct own-speech hearings (see
        # _own_many): say() itself now volunteers crossings first,
        # which would leave respond() only the verbatim reply.
        _own_many(brain._talkable())

        result = brain.respond("the")
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertEqual(result["cue_token"], "the")
        self.assertIsNone(result["generated"])
        novel = result["generated_novel"]
        self.assertIsNotNone(novel)
        self.assertEqual(novel["mode"], "generated_novel")
        self.assertEqual(novel["sources"], [TEL, COMP])
        self.assertTrue(novel["novel"])
        self.assertTrue(all(s["substrate"]["validated"]
                            for s in novel["steps"]))


if __name__ == "__main__":
    unittest.main()
