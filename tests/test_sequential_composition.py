"""Tests for sequential-gated composition (compose passes BOTH gates).

What is being proved, against the live brain:

- ``compose()`` now chooses a candidate only if it passes BOTH
  substrate gates, in order: (1) bag-of-tokens pool completion
  (``bag_validated``), then (2) sequential in-order validation
  (``sequential``, every token step at threshold in candidate
  token order). ``substrate["validated"]`` means both passed;
- the gate is real, not decoration: a candidate that passes the
  bag gate but fails a sequential step (sequential threshold
  made unreachable only during the sequential calls) is rejected
  with per-candidate evidence, then composes again once the
  sequential gate is restored;
- skipping works: when the first BFS candidate fails only the
  sequential gate, the next bounded candidate that passes both
  gates wins (``candidates_tried == 2``);
- honest no_composition evidence: with the pool threshold
  unreachable, every tried candidate records bag + sequential
  verdicts and steps, and ``total_drive_spikes`` accounts for
  every drive the search made;
- accounting equality: ``total_drive_spikes`` equals the pool's
  own drive-spike delta for the call, and equals the sum of the
  per-candidate totals (for a first-candidate win it also equals
  the chosen candidate's bag + sequential drives);
- ``respond(mode="composed")`` is sequential-gated too (with
  the sequential gate forced to fail, the reply is not composed);
- proven behaviour is preserved: novel lines + cue variants,
  ``say_composed()``, single-cue whole recall, stranger
  rejection (drives nothing), ``predict_next`` unchanged,
  sleep + background-swap persistence, purity wrt memory
  storage, and the same surface through ``NIBrain``.

Honest boundary unchanged: candidates are still found by BFS
over attested transitions (the pool does not search); pool codes
are per-token patterns, so the sequential gate proves each step
fired and completed in order -- word order comes from attested
transitions. No grammar or semantics is claimed, thresholds are
unchanged (0.35), and no sentences are hard-coded.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMPASS = "the compass shows north"
TEL_NORTH = "the telescope shows north"
COMPASS_RINGS = "the compass shows rings"
TAUGHT = {TEL, COMPASS}
TEL_NORTH_TOKENS = ("the", "telescope", "shows", "north")
COMPASS_RINGS_TOKENS = ("the", "compass", "shows", "rings")


def _taught():
    tb = TalkableBrain(seed=42)
    tb.hear(TEL)
    tb.hear(COMPASS)
    return tb


def _patch_sequential_threshold(tb, threshold, only_for=None):
    """Make sequential validation use an unreachable threshold.

    Returns a restore callable. The bag gate runs before the
    sequential gate in ``compose`` and uses the pool threshold
    as-is, so raising it only inside the sequential calls
    isolates gate 2. ``only_for`` limits the failure to one
    candidate token tuple.
    """
    pool = tb.memory.pool
    original = tb._sequential_substrate_evidence
    state = {"failed": False}

    def patched(tokens):
        if only_for is not None and tuple(tokens) != only_for:
            return original(tokens)
        if only_for is not None and state["failed"]:
            return original(tokens)
        state["failed"] = True
        saved = pool.completion_threshold
        pool.completion_threshold = threshold
        try:
            return original(tokens)
        finally:
            pool.completion_threshold = saved

    tb._sequential_substrate_evidence = patched

    def restore():
        tb._sequential_substrate_evidence = original

    return restore


class TestSequentialGate(unittest.TestCase):
    def test_chosen_candidate_passes_both_gates_and_accounting(self):
        tb = _taught()
        pool = tb.memory.pool
        before = pool.drive_spikes_total
        result = tb.compose()
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertTrue(result["novel"])
        self.assertNotIn(result["text"], TAUGHT)
        sub = result["substrate"]
        # Both gates, in order: overall validated means both.
        self.assertTrue(sub["validated"])
        self.assertTrue(sub["bag_validated"])
        self.assertTrue(sub["sequential"]["validated"])
        self.assertEqual([s["token"] for s in
                          sub["sequential"]["steps"]],
                         list(TEL_NORTH_TOKENS))
        self.assertEqual([s["position"] for s in
                          sub["sequential"]["steps"]], [0, 1, 2, 3])
        for step in sub["sequential"]["steps"]:
            self.assertTrue(step["validated"])
            self.assertGreaterEqual(step["overlap"],
                                    sub["sequential"]["threshold"])
        # First BFS candidate passed both, so it is the only try.
        self.assertEqual(sub["candidates_tried"], 1)
        self.assertEqual(len(sub["candidate_evidence"]), 1)
        record = sub["candidate_evidence"][0]
        self.assertEqual(tuple(record["tokens"]), TEL_NORTH_TOKENS)
        self.assertEqual(record["text"], TEL_NORTH)
        self.assertEqual(record["source_indexes"], [0, 1])
        self.assertTrue(record["bag_validated"])
        self.assertTrue(record["sequential_validated"])
        self.assertTrue(record["validated"])
        self.assertEqual(record["drive_spikes"], sub["drive_spikes"])
        self.assertEqual(record["sequential_drive_spikes"],
                         sub["sequential"]["drive_spikes"])
        # Accounting: total == bag + sequential == pool delta.
        self.assertEqual(sub["total_drive_spikes"],
                         sub["drive_spikes"]
                         + sub["sequential"]["drive_spikes"])
        self.assertEqual(sub["total_drive_spikes"],
                         record["total_drive_spikes"])
        self.assertEqual(pool.drive_spikes_total - before,
                         sub["total_drive_spikes"])

    def test_bag_passing_sequential_failing_candidate_is_rejected(self):
        tb = _taught()
        pool = tb.memory.pool
        restore = _patch_sequential_threshold(tb, 2.0)
        try:
            before = pool.drive_spikes_total
            result = tb.compose()
            delta = pool.drive_spikes_total - before
        finally:
            restore()
        self.assertEqual(result["mode"], "no_composition")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["novel"])
        sub = result["substrate"]
        self.assertFalse(sub["validated"])
        # The bag gate passed for every candidate; only the
        # sequential gate rejected them (threshold 2.0 recorded).
        self.assertEqual(sub["candidates_tried"], 2)
        self.assertEqual(len(sub["candidate_evidence"]), 2)
        self.assertEqual([tuple(r["tokens"]) for r in
                          sub["candidate_evidence"]],
                         [TEL_NORTH_TOKENS, COMPASS_RINGS_TOKENS])
        for record in sub["candidate_evidence"]:
            self.assertTrue(record["bag_validated"])
            self.assertFalse(record["sequential_validated"])
            self.assertFalse(record["validated"])
            self.assertEqual(record["sequential"]["threshold"], 2.0)
            self.assertEqual([s["token"] for s in
                              record["sequential"]["steps"]],
                             record["tokens"])
            for step in record["sequential"]["steps"]:
                self.assertFalse(step["validated"])
                self.assertGreater(step["drive_spikes"], 0)
        self.assertEqual(sub["total_drive_spikes"], delta)
        self.assertEqual(
            sub["total_drive_spikes"],
            sum(r["total_drive_spikes"]
                for r in sub["candidate_evidence"]))
        # With the real sequential gate restored, it composes.
        again = tb.compose()
        self.assertEqual(again["text"], TEL_NORTH)
        self.assertTrue(again["substrate"]["validated"])
        self.assertTrue(again["substrate"]["sequential"]["validated"])

    def test_sequential_failing_first_candidate_skipped_to_next(self):
        tb = _taught()
        pool = tb.memory.pool
        restore = _patch_sequential_threshold(
            tb, 2.0, only_for=TEL_NORTH_TOKENS)
        try:
            before = pool.drive_spikes_total
            result = tb.compose()
            delta = pool.drive_spikes_total - before
        finally:
            restore()
        # First candidate passed bag, failed sequential; the
        # second bounded candidate passed both and won.
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], COMPASS_RINGS)
        self.assertNotIn(result["text"], TAUGHT)
        sub = result["substrate"]
        self.assertTrue(sub["validated"])
        self.assertTrue(sub["bag_validated"])
        self.assertTrue(sub["sequential"]["validated"])
        self.assertEqual(sub["candidates_tried"], 2)
        self.assertEqual(len(sub["candidate_evidence"]), 2)
        first, second = sub["candidate_evidence"]
        self.assertEqual(tuple(first["tokens"]), TEL_NORTH_TOKENS)
        self.assertTrue(first["bag_validated"])
        self.assertFalse(first["sequential_validated"])
        self.assertFalse(first["validated"])
        self.assertEqual(tuple(second["tokens"]),
                         COMPASS_RINGS_TOKENS)
        self.assertTrue(second["bag_validated"])
        self.assertTrue(second["sequential_validated"])
        self.assertTrue(second["validated"])
        # Top-level drive_spikes/sequential describe the chosen
        # (second) candidate; the total accounts for both tries.
        self.assertEqual(sub["drive_spikes"], second["drive_spikes"])
        self.assertEqual(sub["sequential"]["drive_spikes"],
                         second["sequential_drive_spikes"])
        self.assertGreater(sub["total_drive_spikes"],
                           sub["drive_spikes"]
                           + sub["sequential"]["drive_spikes"])
        self.assertEqual(sub["total_drive_spikes"], delta)
        self.assertEqual(
            sub["total_drive_spikes"],
            sum(r["total_drive_spikes"]
                for r in sub["candidate_evidence"]))

    def test_unreachable_threshold_rejects_with_sequential_evidence(self):
        tb = _taught()
        pool = tb.memory.pool
        original = pool.completion_threshold
        pool.completion_threshold = 2.0  # no overlap can reach this
        try:
            before = pool.drive_spikes_total
            result = tb.compose()
            delta = pool.drive_spikes_total - before
        finally:
            pool.completion_threshold = original
        self.assertEqual(result["mode"], "no_composition")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["novel"])
        sub = result["substrate"]
        self.assertFalse(sub["validated"])
        self.assertFalse(sub["bag_validated"])
        self.assertFalse(sub["sequential"]["validated"])
        self.assertEqual(sub["candidates_tried"], 2)
        self.assertEqual(len(sub["candidate_evidence"]), 2)
        for record in sub["candidate_evidence"]:
            self.assertFalse(record["bag_validated"])
            self.assertFalse(record["sequential_validated"])
            self.assertFalse(record["validated"])
            self.assertEqual(record["sequential"]["threshold"], 2.0)
            self.assertEqual([s["token"] for s in
                              record["sequential"]["steps"]],
                             record["tokens"])
        self.assertGreater(sub["total_drive_spikes"], 0)
        self.assertEqual(sub["total_drive_spikes"], delta)
        # Restored threshold: composition works again.
        again = tb.compose()
        self.assertEqual(again["text"], TEL_NORTH)
        self.assertTrue(again["substrate"]["validated"])

    def test_cue_variants_still_compose_through_both_gates(self):
        tb = _taught()
        tel = tb.compose("telescope")
        self.assertEqual(tel["text"], TEL_NORTH)
        self.assertTrue(tel["substrate"]["validated"])
        self.assertTrue(tel["substrate"]["bag_validated"])
        self.assertTrue(tel["substrate"]["sequential"]["validated"])
        comp = tb.compose("compass")
        self.assertEqual(comp["text"], COMPASS_RINGS)
        self.assertTrue(comp["substrate"]["validated"])
        self.assertEqual([s["token"] for s in
                          comp["substrate"]["sequential"]["steps"]],
                         list(COMPASS_RINGS_TOKENS))


class TestSequentialGateSurfaces(unittest.TestCase):
    def test_respond_composed_carries_both_gates(self):
        tb = _taught()
        result = tb.respond("telescope compass")
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], TEL_NORTH)
        sub = result["composed"]["substrate"]
        self.assertTrue(sub["validated"])
        self.assertTrue(sub["bag_validated"])
        self.assertTrue(sub["sequential"]["validated"])
        self.assertEqual([s["token"] for s in
                          sub["sequential"]["steps"]],
                         list(TEL_NORTH_TOKENS))
        self.assertGreaterEqual(sub["candidates_tried"], 1)
        self.assertEqual(len(sub["candidate_evidence"]),
                         sub["candidates_tried"])

    def test_respond_not_composed_when_sequential_gate_fails(self):
        tb = _taught()
        restore = _patch_sequential_threshold(tb, 2.0)
        try:
            result = tb.respond("telescope compass")
        finally:
            restore()
        # No candidate passes both gates, so there is no composed
        # reply; the brain falls back to whole recall instead of
        # speaking a sequential-rejected line.
        self.assertNotEqual(result["mode"], "composed")
        self.assertIsNone(result["composed"])
        # Restored: the same turn composes.
        tb2 = _taught()
        restored = tb2.respond("telescope compass")
        self.assertEqual(restored["mode"], "composed")
        self.assertTrue(restored["composed"]["substrate"]
                        ["sequential"]["validated"])

    def test_say_composed_still_works_and_never_reoffers(self):
        tb = _taught()
        said = tb.say_composed("telescope")
        self.assertEqual(said, TEL_NORTH)
        self.assertNotIn(said, TAUGHT)
        self.assertEqual(tb.compose("telescope")["text"], "")

    def test_compose_pure_wrt_memory_storage_but_drives(self):
        tb = _taught()
        pool = tb.memory.pool
        versions_before = tb.memory.memory_versions()
        texts_before = {m.content["text"] for m in
                        tb.memory.hippocampus.memories.values()
                        if m.content.get("kind") == "chat"}
        patterns_before = dict(pool.patterns)
        entries_before = set(pool.entries)
        drives_before = pool.drive_calls
        result = tb.compose("compass")
        self.assertEqual(result["text"], COMPASS_RINGS)
        self.assertEqual(tb.memory.memory_versions(), versions_before)
        texts_after = {m.content["text"] for m in
                       tb.memory.hippocampus.memories.values()
                       if m.content.get("kind") == "chat"}
        self.assertEqual(texts_after, texts_before)
        self.assertEqual(pool.patterns, patterns_before)
        self.assertEqual(set(pool.entries), entries_before)
        self.assertGreater(pool.drive_calls, drives_before)

    def test_nibrain_delegation_carries_both_gates(self):
        brain = NIBrain(name="sequential_composer")
        brain.hear(TEL)
        brain.hear(COMPASS)
        result = brain.compose("telescope")
        self.assertEqual(result["text"], TEL_NORTH)
        sub = result["substrate"]
        self.assertTrue(sub["validated"])
        self.assertTrue(sub["bag_validated"])
        self.assertTrue(sub["sequential"]["validated"])
        self.assertEqual([s["token"] for s in
                          sub["sequential"]["steps"]],
                         list(TEL_NORTH_TOKENS))


class TestSequentialGateRegressions(unittest.TestCase):
    def test_predict_next_unchanged(self):
        tb = _taught()
        result = tb.predict_next("the telescope shows")
        self.assertEqual(result["mode"], "prediction")
        self.assertEqual(result["token"], "rings")
        self.assertTrue(result["substrate"]["validated"])
        self.assertEqual([s["token"] for s in
                          result["substrate"]["steps"]],
                         ["the", "telescope", "shows", "rings"])
        refused = tb.predict_next("north the")
        self.assertEqual(refused["mode"], "no_prediction")
        self.assertEqual(refused["reason"], "unknown_prefix")

    def test_single_cue_recall_and_stranger_drive_nothing(self):
        tb = _taught()
        pool = tb.memory.pool
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)
        drives_before = (pool.drive_calls, pool.drive_spikes_total)
        stranger = tb.compose("qxzvblorp")
        self.assertEqual(stranger["mode"], "no_composition")
        self.assertEqual(stranger["substrate"]["candidates_tried"], 0)
        self.assertEqual(stranger["substrate"]["candidate_evidence"], [])
        self.assertEqual(stranger["substrate"]["total_drive_spikes"], 0)
        self.assertEqual((pool.drive_calls, pool.drive_spikes_total),
                         drives_before)
        turn = tb.respond("qxzvblorp")
        self.assertNotEqual(turn["mode"], "recall")
        self.assertNotEqual(turn["mode"], "composed")
        self.assertIsNone(turn["composed"])

    def test_sleep_keeps_both_gates(self):
        tb = _taught()
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)
        result = tb.compose("compass")
        self.assertEqual(result["text"], COMPASS_RINGS)
        self.assertTrue(result["substrate"]["validated"])
        self.assertTrue(result["substrate"]["bag_validated"])
        self.assertTrue(result["substrate"]["sequential"]["validated"])
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)

    def test_background_swap_keeps_both_gates(self):
        tb = _taught()
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(30))
        result = tb.respond("telescope?")
        self.assertTrue(result["swap"]["applied"])
        self.assertEqual(result["mode"], "recall")
        composed = tb.compose()
        self.assertEqual(composed["text"], TEL_NORTH)
        self.assertTrue(composed["substrate"]["validated"])
        self.assertTrue(composed["substrate"]["sequential"]
                        ["validated"])
        self.assertEqual(composed["sources"], [TEL, COMPASS])


if __name__ == "__main__":
    unittest.main()
