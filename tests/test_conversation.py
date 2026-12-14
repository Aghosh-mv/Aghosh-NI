"""Tests for the talkable brain (ni/conversation.py).

What is being proved, against the live brain:

- ``tokenize`` splits free text into lowercase word tokens;
- ``hear()`` stores the utterance (kind="chat") plus one token-link
  memory per word, so a single word is a partial cue;
- ``respond()`` recalls *before* storing the new utterance and
  replies with the whole remembered utterance (mode="recall");
- a stranger word never produces a fake recall (mode is
  "spontaneous" from real memory, never "recall" with a cue token);
- an empty brain stays silent: ``say()`` returns "" and ``respond()``
  returns mode="no_memory" -- silence, not confabulation;
- ``say()`` volunteers a learned utterance freely;
- teaching A then B keeps both recallable in later turns
  (no forgetting across turns);
- background consolidation swaps in between turns during chat:
  a line heard while it runs is recallable after the swap, and so
  is everything learned before it;
- the same surface works through ``NIBrain`` delegations
  (``brain.hear/chat/say``).
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain, tokenize


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_splits_words(self):
        self.assertEqual(tokenize("Hello, World! rain-root 42"),
                         ["hello", "world", "rain", "root", "42"])

    def test_empty_text(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("?!..."), [])


class TestHearing(unittest.TestCase):
    def test_hear_returns_tokens_and_stores_chat_memory(self):
        tb = TalkableBrain()
        result = tb.hear("i like rainroot games")
        self.assertEqual(result["status"], "heard")
        self.assertEqual(result["tokens"], ["i", "like", "rainroot", "games"])
        chat = [m.content for m in tb.memory.hippocampus.memories.values()
                if m.content.get("kind") == "chat"]
        self.assertEqual(len(chat), 1)
        self.assertEqual(chat[0]["text"], "i like rainroot games")
        self.assertEqual(chat[0]["speaker"], "user")

    def test_hear_empty_is_noop(self):
        tb = TalkableBrain()
        self.assertEqual(tb.hear("   ")["status"], "empty")
        self.assertEqual(tb.memory.memory_versions()["logged"], 0)


class TestRespondRecall(unittest.TestCase):
    def _taught(self):
        tb = TalkableBrain(seed=42)
        tb.hear("i like rainroot games")
        tb.hear("my favourite colour is blue")
        return tb

    def test_single_word_cues_whole_utterance(self):
        result = self._taught().respond("what about rainroot?")
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], "i like rainroot games")
        self.assertEqual(result["cue_token"], "rainroot")

    def test_second_cue_still_works_after_first_turn(self):
        tb = self._taught()
        tb.respond("what about rainroot?")
        result = tb.respond("colour?")
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], "my favourite colour is blue")

    def test_stranger_word_is_not_a_fake_recall(self):
        result = self._taught().respond("qxzvblorp")
        self.assertNotEqual(result["mode"], "recall")
        self.assertIsNone(result["cue_token"])
        # It may volunteer something real it remembers, nothing invented.
        self.assertIn(result["text"],
                      ("i like rainroot games",
                       "my favourite colour is blue"))

    def test_respond_does_not_echo_the_current_turn(self):
        # Recall runs before the new utterance is stored, so a cue
        # cannot complete to the very text just sent.
        tb = TalkableBrain()
        result = tb.respond("brandnewtoken sentence here")
        self.assertNotEqual(result["text"], "brandnewtoken sentence here")


class TestEmptyBrain(unittest.TestCase):
    def test_say_on_empty_brain_is_silence(self):
        self.assertEqual(TalkableBrain().say(), "")

    def test_respond_on_empty_brain_reports_no_memory(self):
        result = TalkableBrain().respond("hello anyone there")
        self.assertEqual(result["mode"], "no_memory")
        self.assertEqual(result["text"], "")


class TestSayFreely(unittest.TestCase):
    def test_say_volunteers_a_learned_utterance(self):
        tb = TalkableBrain(seed=1)
        tb.hear("my favourite colour is blue")
        self.assertEqual(tb.say(), "my favourite colour is blue")

    def test_say_only_returns_things_it_actually_heard(self):
        tb = TalkableBrain(seed=42)
        learned = {"i like rainroot games", "my favourite colour is blue"}
        tb.hear("i like rainroot games")
        tb.hear("my favourite colour is blue")
        for _ in range(5):
            self.assertIn(tb.say(), learned)


class TestTeachTwoLines(unittest.TestCase):
    def test_teach_a_then_b_both_stay_recallable(self):
        tb = TalkableBrain(seed=3)
        tb.hear("alpha lantern glows softly")
        tb.hear("beta compass points north")
        self.assertEqual(tb.respond("lantern?")["text"],
                         "alpha lantern glows softly")
        self.assertEqual(tb.respond("compass?")["text"],
                         "beta compass points north")


class TestBackgroundSwapBetweenTurns(unittest.TestCase):
    def test_line_heard_during_consolidation_survives_swap(self):
        tb = TalkableBrain(seed=42)
        tb.hear("i like rainroot games")
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        # Heard after the snapshot was taken: this is the tail.
        tb.hear("the telescope shows rings")
        self.assertTrue(tb.wait_background(30))
        result = tb.respond("telescope?")
        self.assertTrue(result["swap"]["applied"])
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], "the telescope shows rings")
        # And what was learned before consolidation still recalls.
        again = tb.respond("rainroot?")
        self.assertEqual(again["mode"], "recall")
        self.assertEqual(again["text"], "i like rainroot games")


class TestBrainDelegation(unittest.TestCase):
    def test_nibrain_talkable_surface(self):
        brain = NIBrain(name="direct_brain")
        self.assertEqual(brain.say(), "")
        heard = brain.hear("the telescope shows rings")
        self.assertEqual(heard["status"], "heard")
        reply = brain.chat("telescope?")
        self.assertEqual(reply["mode"], "recall")
        self.assertEqual(reply["text"], "the telescope shows rings")
        self.assertIsInstance(brain.say(), str)
        # The talkable view of this same brain (cached adapter) is
        # what carries turn/background state; the plain brain state
        # exposes the memory versions directly.
        self.assertIn("talkable", brain._talkable().get_state())
        self.assertIn("versions", brain.get_state()["memory"])


if __name__ == "__main__":
    unittest.main()
