"""Tests for sequence-aware prediction (predict_next).

What is being proved, against the live brain:

- ``predict_next(prefix)`` returns only a token attested
  immediately after that exact contiguous prefix in a heard
  user-spoken line: after "the telescope shows" -> "rings";
  after "the compass shows" -> "north"; provenance names the
  attesting source(s);
- order is the constraint: a token attested elsewhere but never
  after this prefix is never a candidate ("north the" and
  "shows the" are ``unknown_prefix``);
- an ambiguous prefix lists every bounded attested continuation
  in first-seen order (after "shows": ["rings", "north"]) and
  chooses the first substrate-validated one;
- validation is sequential and real: prefix tokens then the
  candidate are driven one at a time in order through the one
  unified pool, each step reports spikes/overlap/validated, and
  the pool's own drive accounting matches the summed candidate
  evidence exactly;
- purity is with respect to memory storage: versions, stored
  texts and pool patterns/entries are unchanged while drive
  counters move;
- honest refusals drive nothing: unknown prefix, end-of-line,
  too-few-sources (empty brain / a single heard line -- the same
  rule composition uses) all yield ``no_prediction``; empty or
  missing prefixes and bad bounds raise ``ValueError``; a list
  prefix of one-token items works;
- ``compose()`` keeps its proven choices and now selects by
  BOTH gates (bag-of-tokens pool completion, then sequential
  in-order validation; first passing both wins) -- the proven
  lines pass both, so the choices are unchanged;
- regressions: single-cue whole recall, stranger rejection,
  sleep and background-swap persistence, repeated token only
  when attested, and the same surface through ``NIBrain``.

Honest boundary unchanged: attested transitions supply word
order; sequential pool drive proves each step fired in order.
No grammar or semantics is claimed. See ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMPASS = "the compass shows north"
TEL_NORTH = "the telescope shows north"
TAUGHT = {TEL, COMPASS}


def _taught():
    tb = TalkableBrain(seed=42)
    tb.hear(TEL)
    tb.hear(COMPASS)
    return tb


class TestPredictPure(unittest.TestCase):
    """Read-only prediction proofs on one shared taught brain."""

    @classmethod
    def setUpClass(cls):
        cls.tb = _taught()

    def test_multi_token_prefix_prediction(self):
        result = self.tb.predict_next("the telescope shows")
        self.assertEqual(result["mode"], "prediction")
        self.assertEqual(result["token"], "rings")
        self.assertEqual(result["next_token"], "rings")
        self.assertEqual(result["text"], "rings")
        self.assertEqual(result["completion"], TEL)
        self.assertEqual(result["prefix"], "the telescope shows")
        self.assertEqual(result["prefix_tokens"],
                         ["the", "telescope", "shows"])
        self.assertEqual(result["sources"], [TEL])
        self.assertEqual(result["source_indexes"], [0])
        self.assertEqual(result["prefix_sources"], [TEL])
        self.assertEqual(result["prefix_source_indexes"], [0])
        self.assertEqual([c["token"] for c in result["candidates"]],
                         ["rings"])
        self.assertTrue(result["attested"])
        self.assertFalse(result["novel"])
        self.assertEqual(result["reason"],
                         "attested_transition_substrate_validated")

    def test_second_line_prediction(self):
        result = self.tb.predict_next("the compass shows")
        self.assertEqual(result["mode"], "prediction")
        self.assertEqual(result["token"], "north")
        self.assertEqual(result["completion"], COMPASS)
        self.assertEqual(result["sources"], [COMPASS])
        self.assertEqual(result["source_indexes"], [1])
        self.assertEqual([c["token"] for c in result["candidates"]],
                         ["north"])

    def test_list_prefix_accepted(self):
        by_list = self.tb.predict_next(["the", "telescope", "shows"])
        self.assertEqual(by_list["token"], "rings")
        by_tuple = self.tb.predict_next(("shows",))
        self.assertEqual(by_tuple["mode"], "prediction")
        self.assertEqual([c["token"] for c in by_tuple["candidates"]],
                         ["rings", "north"])

    def test_order_matters_never_predicts_unattested_position(self):
        # "north" is heard, but never after "the telescope shows",
        # and never followed by "the".
        result = self.tb.predict_next("the telescope shows")
        self.assertNotIn("north",
                         [c["token"] for c in result["candidates"]])
        for bad_prefix in ("north the", "shows the", "rings the"):
            drives = (self.tb.memory.pool.drive_calls,
                      self.tb.memory.pool.drive_spikes_total)
            refused = self.tb.predict_next(bad_prefix)
            self.assertEqual(refused["mode"], "no_prediction")
            self.assertEqual(refused["reason"], "unknown_prefix")
            self.assertEqual(refused["token"], "")
            self.assertEqual(refused["candidates"], [])
            self.assertFalse(refused["attested"])
            self.assertEqual(
                (self.tb.memory.pool.drive_calls,
                 self.tb.memory.pool.drive_spikes_total), drives)

    def test_end_of_line_is_honest_no_prediction(self):
        drives = (self.tb.memory.pool.drive_calls,
                  self.tb.memory.pool.drive_spikes_total)
        result = self.tb.predict_next(TEL)
        self.assertEqual(result["mode"], "no_prediction")
        self.assertEqual(result["reason"], "end_of_line")
        self.assertEqual(result["token"], "")
        self.assertEqual(result["completion"], TEL)
        self.assertEqual(result["prefix_sources"], [TEL])
        self.assertEqual(result["candidates"], [])
        self.assertEqual(
            (self.tb.memory.pool.drive_calls,
             self.tb.memory.pool.drive_spikes_total), drives)

    def test_ambiguous_prefix_lists_all_bounded_candidates(self):
        pool = self.tb.memory.pool
        before = pool.drive_spikes_total
        result = self.tb.predict_next("shows")
        candidates = result["candidates"]
        self.assertEqual([c["token"] for c in candidates],
                         ["rings", "north"])
        self.assertEqual(result["token"], "rings")
        self.assertEqual(result["candidates_tried"], 2)
        for cand in candidates:
            self.assertTrue(cand["validated"])
            self.assertTrue(cand["substrate"]["validated"])
            self.assertEqual(
                [s["token"] for s in cand["substrate"]["steps"]],
                ["shows", cand["token"]])
        # Every bounded candidate was really driven: the pool's
        # accounting for this call equals the summed evidence.
        self.assertEqual(pool.drive_spikes_total - before,
                         sum(c["substrate"]["drive_spikes"]
                             for c in candidates))

    def test_max_candidates_bounds_candidates(self):
        result = self.tb.predict_next("shows", max_candidates=1)
        self.assertEqual([c["token"] for c in result["candidates"]],
                         ["rings"])
        self.assertEqual(result["token"], "rings")
        self.assertEqual(result["candidates_tried"], 1)

    def test_sequential_steps_in_order_with_real_drive(self):
        pool = self.tb.memory.pool
        before = pool.drive_spikes_total
        result = self.tb.predict_next("the telescope shows")
        seq = result["substrate"]
        self.assertTrue(seq["validated"])
        self.assertEqual([s["token"] for s in seq["steps"]],
                         ["the", "telescope", "shows", "rings"])
        self.assertEqual([s["position"] for s in seq["steps"]],
                         [0, 1, 2, 3])
        for step in seq["steps"]:
            self.assertTrue(step["validated"])
            self.assertGreaterEqual(step["overlap"], seq["threshold"])
            self.assertGreater(step["drive_spikes"], 0)
            self.assertGreater(step["cue_units"], 0)
            self.assertGreater(step["completed_units"], 0)
        self.assertEqual(seq["drive_spikes"],
                         sum(s["drive_spikes"] for s in seq["steps"]))
        self.assertEqual(pool.drive_spikes_total - before,
                         seq["drive_spikes"])
        # The shared network really spiked: pool is the brain.
        self.assertIs(self.tb.brain.network, pool.network)
        self.assertGreater(pool.drive_calls, 0)

    def test_predict_is_pure_wrt_memory_storage_but_drives(self):
        pool = self.tb.memory.pool
        versions_before = self.tb.memory.memory_versions()
        texts_before = {m.content["text"] for m in
                        self.tb.memory.hippocampus.memories.values()
                        if m.content.get("kind") == "chat"}
        patterns_before = dict(pool.patterns)
        entries_before = set(pool.entries)
        drives_before = pool.drive_calls

        self.tb.predict_next("the telescope shows")
        self.tb.predict_next("shows")
        self.tb.predict_next("the compass shows")

        self.assertEqual(self.tb.memory.memory_versions(),
                         versions_before)
        texts_after = {m.content["text"] for m in
                       self.tb.memory.hippocampus.memories.values()
                       if m.content.get("kind") == "chat"}
        self.assertEqual(texts_after, texts_before)
        self.assertEqual(pool.patterns, patterns_before)
        self.assertEqual(set(pool.entries), entries_before)
        self.assertGreater(pool.drive_calls, drives_before)

    def test_bad_prefix_and_bounds_are_errors(self):
        for bad in (None, "", "   ", [], (), ["telescope shows"],
                    [""]):
            with self.assertRaises(ValueError):
                self.tb.predict_next(bad)
        for bad_bound in (0, -1, 1.5, "2", True):
            with self.assertRaises(ValueError):
                self.tb.predict_next("shows",
                                     max_candidates=bad_bound)

    def test_compose_carries_sequential_evidence(self):
        result = self.tb.compose()
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], TEL_NORTH)
        sub = result["substrate"]
        self.assertTrue(sub["validated"])
        seq = sub["sequential"]
        self.assertTrue(seq["validated"])
        self.assertEqual([s["token"] for s in seq["steps"]],
                         result["tokens"])
        self.assertEqual([s["position"] for s in seq["steps"]],
                         [0, 1, 2, 3])
        for step in seq["steps"]:
            self.assertTrue(step["validated"])
            self.assertGreater(step["drive_spikes"], 0)


class TestPredictBoundaries(unittest.TestCase):
    def test_empty_brain_too_few_sources_drives_nothing(self):
        tb = TalkableBrain(seed=1)
        drives = (tb.memory.pool.drive_calls,
                  tb.memory.pool.drive_spikes_total)
        result = tb.predict_next("shows")
        self.assertEqual(result["mode"], "no_prediction")
        self.assertEqual(result["reason"], "too_few_sources")
        self.assertEqual(result["token"], "")
        self.assertEqual(result["candidates"], [])
        self.assertEqual((tb.memory.pool.drive_calls,
                          tb.memory.pool.drive_spikes_total), drives)

    def test_single_source_line_drives_nothing(self):
        tb = TalkableBrain(seed=42)
        tb.hear(TEL)
        drives = (tb.memory.pool.drive_calls,
                  tb.memory.pool.drive_spikes_total)
        result = tb.predict_next("the telescope shows")
        self.assertEqual(result["mode"], "no_prediction")
        self.assertEqual(result["reason"], "too_few_sources")
        self.assertEqual((tb.memory.pool.drive_calls,
                          tb.memory.pool.drive_spikes_total), drives)

    def test_repeated_token_only_when_attested(self):
        tb = TalkableBrain(seed=42)
        buffalo = "the buffalo buffalo wanders"
        tb.hear(buffalo)
        tb.hear(COMPASS)
        result = tb.predict_next("buffalo")
        self.assertEqual(result["mode"], "prediction")
        self.assertEqual(result["token"], "buffalo")
        self.assertEqual(result["sources"], [buffalo])
        result2 = tb.predict_next("the buffalo buffalo")
        self.assertEqual(result2["token"], "wanders")
        # A repeat that was never attested is not predicted.
        refused = tb.predict_next("wanders buffalo")
        self.assertEqual(refused["mode"], "no_prediction")
        self.assertEqual(refused["reason"], "unknown_prefix")


class TestPredictPersistence(unittest.TestCase):
    def test_sleep_keeps_prediction_and_recall(self):
        tb = _taught()
        before = tb.predict_next("the telescope shows")
        self.assertEqual(before["token"], "rings")
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)
        after = tb.predict_next("the telescope shows")
        self.assertEqual(after["mode"], "prediction")
        self.assertEqual(after["token"], "rings")
        self.assertTrue(after["substrate"]["validated"])
        self.assertEqual([s["token"] for s in
                          after["substrate"]["steps"]],
                         ["the", "telescope", "shows", "rings"])
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)

    def test_background_swap_keeps_prediction(self):
        tb = _taught()
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(30))
        # A recall turn triggers the between-turns swap.
        result = tb.respond("telescope?")
        self.assertTrue(result["swap"]["applied"])
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], TEL)
        predicted = tb.predict_next("the compass shows")
        self.assertEqual(predicted["mode"], "prediction")
        self.assertEqual(predicted["token"], "north")
        self.assertTrue(predicted["substrate"]["validated"])
        composed = tb.compose()
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertTrue(composed["substrate"]["sequential"]["validated"])


class TestBrainDelegationAndRegressions(unittest.TestCase):
    def test_nibrain_predict_surface(self):
        brain = NIBrain(name="direct_predictor")
        empty = brain.predict_next("shows")
        self.assertEqual(empty["mode"], "no_prediction")
        self.assertEqual(empty["reason"], "too_few_sources")
        brain.hear(TEL)
        brain.hear(COMPASS)
        result = brain.predict_next("the telescope shows")
        self.assertEqual(result["mode"], "prediction")
        self.assertEqual(result["token"], "rings")
        self.assertEqual(result["sources"], [TEL])
        self.assertTrue(result["substrate"]["validated"])
        by_list = brain.predict_next(["the", "compass", "shows"])
        self.assertEqual(by_list["token"], "north")
        stranger = brain.predict_next("qxzvblorp shows")
        self.assertEqual(stranger["mode"], "no_prediction")
        self.assertEqual(stranger["reason"], "unknown_prefix")
        with self.assertRaises(ValueError):
            brain.predict_next("")

    def test_respond_regressions_and_stranger_no_fake(self):
        tb = _taught()
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)
        composed = tb.respond("telescope compass")
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertTrue(
            composed["composed"]["substrate"]["sequential"]["validated"])
        stranger = tb.respond("qxzvblorp")
        self.assertNotEqual(stranger["mode"], "recall")
        self.assertNotEqual(stranger["mode"], "composed")
        predicted = tb.predict_next("qxzvblorp")
        self.assertEqual(predicted["mode"], "no_prediction")
        self.assertEqual(predicted["reason"], "unknown_prefix")


if __name__ == "__main__":
    unittest.main()
