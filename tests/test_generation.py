"""Tests for stepwise (token-by-token) generation (generate).

What is being proved, against the live brain:

- ``generate()`` builds a whole line one token at a time by
  repeatedly asking ``predict_next`` for the token after the exact
  tokens built so far: the default start (first attested source
  start) reproduces the first taught line, and an explicit
  distinct start (``"a"``) generates the second taught branch;
- every recorded step's token is the one ``predict_next`` chose,
  substrate-validated, with sequential substrate steps in the
  exact prefix+token order; generation stops exactly at the
  attested ``end_of_line`` (``steps == len(tokens) - 1``);
- greedy honesty: verbatim taught lines report ``novel=False``
  (``compose`` stored-texts semantics), an ambiguous first step
  takes the first-seen first-validated candidate, and the chosen
  text is deterministic across calls;
- purity wrt memory storage (versions/texts/patterns/entries
  unchanged) while pool drive counters move;
- honest refusals drive nothing: ``too_few_sources`` (empty brain
  / one heard line) and ``unknown_start`` (known non-start token
  or stranger); empty/multi-token starts and bad ``max_tokens``
  raise ``ValueError``; ``max_tokens`` refuses with partial
  tokens/steps while an exact-length bound still succeeds;
- ``say_generated`` stores a generated line once as the brain's
  own speech (excluded from future sources), returns "" on a
  repeat deterministic call and on every refusal, storing
  nothing then;
- regressions: compose both-gates proven line, predict_next,
  single-cue whole recall, stranger never fakes
  recall/compose/predict/generate, sleep and background-swap
  persistence, empty-brain silence, ``NIBrain`` delegation.

Honest boundary unchanged: attested transitions supply which
tokens may follow what; greedy first-validated choice per step
promises no novel crossings; sequential drive proves each step
fired in order with per-token pool codes. No grammar or
semantics is claimed. See ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
ACOMPASS = "a compass shows north"
COMPASS = "the compass shows north"
TEL_NORTH = "the telescope shows north"


def _taught_ab():
    tb = TalkableBrain(seed=42)
    tb.hear(TEL)
    tb.hear(ACOMPASS)
    return tb


def _taught():
    tb = TalkableBrain(seed=42)
    tb.hear(TEL)
    tb.hear(COMPASS)
    return tb


def _own_lines(tb):
    return [m.content["text"]
            for m in tb.memory.hippocampus.memories.values()
            if m.content.get("kind") == "chat"
            and m.content.get("speaker") == tb.name]


def _chat_texts(tb):
    return {m.content["text"]
            for m in tb.memory.hippocampus.memories.values()
            if m.content.get("kind") == "chat"}


class TestGeneratePure(unittest.TestCase):
    """Read-only generation proofs on one shared taught brain."""

    @classmethod
    def setUpClass(cls):
        cls.tb = _taught_ab()

    def test_default_generate_reproduces_first_taught_line(self):
        result = self.tb.generate()
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["reason"],
                         "attested_transition_stepwise_generated")
        self.assertEqual(result["text"], TEL)
        self.assertEqual(result["tokens"], TEL.split())
        self.assertEqual(result["start_token"], "the")
        # Verbatim taught line: greedy generation must not claim
        # novelty it did not produce.
        self.assertFalse(result["novel"])
        self.assertEqual(result["sources"], [TEL])
        self.assertEqual(result["source_indexes"], [0])
        steps = result["steps"]
        self.assertEqual(len(steps), len(result["tokens"]) - 1)
        self.assertEqual([s["token"] for s in steps],
                         ["telescope", "shows", "rings"])
        self.assertEqual([s["prefix_tokens"] for s in steps],
                         [["the"], ["the", "telescope"],
                          ["the", "telescope", "shows"]])
        for step in steps:
            self.assertEqual(step["sources"], [TEL])
            self.assertEqual(step["source_indexes"], [0])
            seq = step["substrate"]
            self.assertTrue(seq["validated"])
            self.assertEqual([s["token"] for s in seq["steps"]],
                             step["prefix_tokens"] + [step["token"]])
            self.assertTrue(all(s["validated"] for s in seq["steps"]))

    def test_explicit_distinct_start_generates_second_branch(self):
        result = self.tb.generate("a")
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["text"], ACOMPASS)
        self.assertEqual(result["tokens"], ACOMPASS.split())
        self.assertEqual(result["start_token"], "a")
        self.assertFalse(result["novel"])
        self.assertEqual(result["sources"], [ACOMPASS])
        self.assertEqual(result["source_indexes"], [1])
        self.assertEqual([s["token"] for s in result["steps"]],
                         ["compass", "shows", "north"])
        self.assertTrue(all(s["substrate"]["validated"]
                            for s in result["steps"]))

    def test_ambiguous_first_step_takes_first_seen_validated(self):
        tb = _taught()
        result = tb.generate()
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["text"], TEL)
        first = result["steps"][0]
        self.assertEqual(first["candidates"], ["telescope", "compass"])
        self.assertEqual(first["candidates_tried"], 2)
        self.assertEqual(first["token"], "telescope")

    def test_deterministic_chosen_text(self):
        first = self.tb.generate()
        second = self.tb.generate()
        self.assertEqual(first["text"], second["text"])
        self.assertEqual(first["tokens"], second["tokens"])
        self.assertEqual(first["sources"], second["sources"])

    def test_generate_is_pure_wrt_memory_storage_but_drives(self):
        pool = self.tb.memory.pool
        versions_before = self.tb.memory.memory_versions()
        texts_before = _chat_texts(self.tb)
        patterns_before = dict(pool.patterns)
        entries_before = set(pool.entries)
        drives_before = pool.drive_calls
        self.tb.generate()
        self.tb.generate("a")
        self.assertEqual(self.tb.memory.memory_versions(),
                         versions_before)
        self.assertEqual(_chat_texts(self.tb), texts_before)
        self.assertEqual(pool.patterns, patterns_before)
        self.assertEqual(set(pool.entries), entries_before)
        self.assertGreater(pool.drive_calls, drives_before)

    def test_too_few_sources_drives_nothing(self):
        empty = TalkableBrain(seed=42)
        drives = empty.memory.pool.drive_calls
        result = empty.generate()
        self.assertEqual(result["mode"], "no_generation")
        self.assertEqual(result["reason"], "too_few_sources")
        self.assertEqual(result["text"], "")
        self.assertEqual(result["tokens"], [])
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["sources"], [])
        self.assertEqual(empty.memory.pool.drive_calls, drives)
        one = TalkableBrain(seed=42)
        one.hear(TEL)
        drives = one.memory.pool.drive_calls
        for start in (None, "the"):
            result = one.generate(start)
            self.assertEqual(result["mode"], "no_generation")
            self.assertEqual(result["reason"], "too_few_sources")
            self.assertEqual(result["tokens"], [])
        self.assertEqual(one.memory.pool.drive_calls, drives)

    def test_unknown_start_drives_nothing(self):
        pool = self.tb.memory.pool
        for start in ("rings", "qxzvblorp"):
            drives = pool.drive_calls
            result = self.tb.generate(start)
            self.assertEqual(result["mode"], "no_generation")
            self.assertEqual(result["reason"], "unknown_start")
            self.assertEqual(result["start_token"], start)
            self.assertEqual(result["text"], "")
            self.assertEqual(result["tokens"], [])
            self.assertEqual(result["steps"], [])
            self.assertFalse(result["novel"])
            self.assertEqual(pool.drive_calls, drives)

    def test_bad_start_and_bound_are_errors(self):
        for bad_start in ("", "   ", "the telescope"):
            with self.assertRaises(ValueError):
                self.tb.generate(bad_start)
        for bad_bound in (0, -1, 1.5, "12", True):
            with self.assertRaises(ValueError):
                self.tb.generate(max_tokens=bad_bound)
        with self.assertRaises(ValueError):
            self.tb.say_generated("the telescope")

    def test_max_tokens_refusal_carries_partial_evidence(self):
        result = self.tb.generate(max_tokens=2)
        self.assertEqual(result["mode"], "no_generation")
        self.assertEqual(result["reason"], "max_tokens")
        self.assertEqual(result["text"], "")
        self.assertEqual(result["tokens"], ["the", "telescope"])
        self.assertEqual(result["start_token"], "the")
        self.assertFalse(result["novel"])
        self.assertEqual(len(result["steps"]), 1)
        self.assertEqual(result["steps"][0]["token"], "telescope")
        self.assertEqual(result["sources"], [TEL])

    def test_max_tokens_exact_line_length_succeeds(self):
        result = self.tb.generate(max_tokens=4)
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["text"], TEL)
        self.assertEqual(len(result["steps"]), 3)


class TestSayGenerated(unittest.TestCase):
    """Own-speech storage: stored once, excluded, never duplicated."""

    def test_say_generated_stores_own_speech_once(self):
        tb = _taught_ab()
        said = tb.say_generated("a")
        self.assertEqual(said, ACOMPASS)
        self.assertEqual(_own_lines(tb), [ACOMPASS])
        # The brain's own line is excluded as a future source:
        # sources are still exactly the two user-spoken lines.
        self.assertEqual([t for t, _ in tb._composition_sources()],
                         [TEL, ACOMPASS])
        # A repeat deterministic call stores no second own line.
        self.assertEqual(tb.say_generated("a"), "")
        self.assertEqual(_own_lines(tb), [ACOMPASS])

    def test_say_generated_refusals_store_nothing(self):
        tb = _taught_ab()
        self.assertEqual(tb.say_generated("rings"), "")
        self.assertEqual(_own_lines(tb), [])
        empty = TalkableBrain(seed=42)
        self.assertEqual(empty.say_generated(), "")
        self.assertEqual(_own_lines(empty), [])


class TestGenerateRegressions(unittest.TestCase):
    """Sleep/background persistence and unchanged surfaces."""

    def test_sleep_keeps_generation(self):
        tb = _taught_ab()
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)
        result = tb.generate("a")
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["text"], ACOMPASS)
        self.assertTrue(all(s["substrate"]["validated"]
                            for s in result["steps"]))

    def test_background_swap_keeps_generation(self):
        tb = _taught_ab()
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(30))
        result = tb.respond("compass?")
        self.assertTrue(result["swap"]["applied"])
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], ACOMPASS)
        generated = tb.generate()
        self.assertEqual(generated["mode"], "generated")
        self.assertEqual(generated["text"], TEL)

    def test_compose_and_predict_unchanged(self):
        tb = _taught()
        composed = tb.compose()
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertTrue(composed["novel"])
        self.assertTrue(composed["substrate"]["validated"])
        self.assertTrue(composed["substrate"]["bag_validated"])
        self.assertTrue(
            composed["substrate"]["sequential"]["validated"])
        predicted = tb.predict_next("the telescope shows")
        self.assertEqual(predicted["mode"], "prediction")
        self.assertEqual(predicted["token"], "rings")
        self.assertTrue(predicted["substrate"]["validated"])

    def test_single_cue_recall_and_stranger_never_fakes(self):
        tb = _taught()
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)
        stranger = tb.respond("qxzvblorp")
        self.assertNotEqual(stranger["mode"], "recall")
        self.assertNotEqual(stranger["mode"], "composed")
        generated = tb.generate("qxzvblorp")
        self.assertEqual(generated["mode"], "no_generation")
        self.assertEqual(generated["reason"], "unknown_start")
        predicted = tb.predict_next("qxzvblorp")
        self.assertEqual(predicted["mode"], "no_prediction")
        self.assertEqual(predicted["reason"], "unknown_prefix")
        composed = tb.compose(cue_token="qxzvblorp")
        self.assertEqual(composed["mode"], "no_composition")

    def test_empty_brain_silence(self):
        tb = TalkableBrain(seed=42)
        reply = tb.respond("hello")
        self.assertEqual(reply["mode"], "no_memory")
        self.assertEqual(reply["text"], "")
        self.assertEqual(tb.say_generated(), "")
        self.assertEqual(_own_lines(tb), [])

    def test_nibrain_delegation(self):
        brain = NIBrain(name="direct_generator")
        empty = brain.generate()
        self.assertEqual(empty["mode"], "no_generation")
        self.assertEqual(empty["reason"], "too_few_sources")
        brain.hear(TEL)
        brain.hear(ACOMPASS)
        result = brain.generate("a")
        self.assertEqual(result["mode"], "generated")
        self.assertEqual(result["text"], ACOMPASS)
        self.assertEqual(brain.say_generated("a"), ACOMPASS)
        self.assertEqual(brain.say_generated("a"), "")


if __name__ == "__main__":
    unittest.main()
