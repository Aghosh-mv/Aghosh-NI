"""Tests for substrate-coupled composition (PR: feature/substrate-composition).

What is being proved, against the live brain:

- ``compose()`` genuinely drives the one unified pool: pool neuron
  spike counts in ``brain.network`` (which *is* ``memory.pool.network``)
  rise during composition, and the result's ``substrate`` evidence
  (drive spikes, spiked/completed units, per-token completion
  overlaps) reflects that real drive;
- the substrate is a gate, not decoration: with the pool completion
  threshold unreachable, composition honestly returns
  ``no_composition`` after driving candidates (evidence shows the
  tries and the spikes);
- purity is with respect to memory *storage*: memory versions,
  stored chat texts and pool patterns/entries are unchanged by
  ``compose()``, while drive counters move as evidence;
- no BFS candidate means no drive: an unknown cue composes nothing
  and drives nothing;
- the novel-line proof and regressions are retained through the
  substrate path: never-stored candidates, ``say_composed()``,
  ``respond(mode="composed")`` carrying substrate evidence, single
  cue whole recall, stranger rejection, and the same surface on
  ``NIBrain``;
- sleep / background-swap persistence of substrate-validated
  composition is covered in tests/test_composition.py.

Honest boundary unchanged: attested local transitions supply word
order; the pool validates token-pattern completion. No grammar or
semantics is claimed.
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


def _pool_neuron_spikes(network):
    return sum(n.spike_count for nid, n in network.neurons.items()
               if nid.startswith("pool_"))


class TestSubstrateDrive(unittest.TestCase):
    def test_compose_drives_unified_pool_neurons(self):
        tb = _taught()
        pool = tb.memory.pool
        network = tb.brain.network
        # One substrate: the brain's network is the pool's network.
        self.assertIs(network, pool.network)
        before_pool_spikes = _pool_neuron_spikes(network)
        before_drive_total = pool.drive_spikes_total
        before_drive_calls = pool.drive_calls
        before_net_spikes = network.total_spikes

        result = tb.compose()

        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertTrue(result["novel"])
        self.assertNotIn(result["text"], TAUGHT)
        sub = result["substrate"]
        self.assertTrue(sub["validated"])
        self.assertGreater(sub["drive_spikes"], 0)
        self.assertGreater(sub["spiked_units"], 0)
        self.assertGreater(sub["cue_units"], 0)
        self.assertGreaterEqual(sub["completed_units"], sub["cue_units"])
        self.assertGreaterEqual(sub["candidates_tried"], 1)
        self.assertEqual(set(sub["token_overlaps"]),
                         {"the", "telescope", "shows", "north"})
        self.assertGreaterEqual(sub["min_token_overlap"],
                                pool.completion_threshold)
        self.assertGreaterEqual(sub["mean_token_overlap"],
                                sub["min_token_overlap"])
        # The drive is real, in the shared network -- not a counter
        # incremented beside it.
        self.assertGreater(pool.drive_spikes_total, before_drive_total)
        self.assertGreater(pool.drive_calls, before_drive_calls)
        self.assertGreater(network.total_spikes, before_net_spikes)
        self.assertGreater(_pool_neuron_spikes(network),
                           before_pool_spikes)
        # Evidence agrees with the pool's own accounting for this
        # call: one bag-of-tokens candidate drive, plus the
        # sequential in-order drive of the chosen candidate.
        # The chosen candidate passed BOTH gates (bag first,
        # then sequential); validated means both.
        self.assertTrue(sub["bag_validated"])
        self.assertEqual(len(sub["candidate_evidence"]), 1)
        self.assertTrue(sub["candidate_evidence"][0]["bag_validated"])
        self.assertTrue(
            sub["candidate_evidence"][0]["sequential_validated"])
        seq = sub["sequential"]
        self.assertTrue(seq["validated"])
        self.assertEqual([step["token"] for step in seq["steps"]],
                         ["the", "telescope", "shows", "north"])
        self.assertEqual(pool.drive_spikes_total - before_drive_total,
                         sub["drive_spikes"] + seq["drive_spikes"])
        self.assertEqual(sub["total_drive_spikes"],
                         sub["drive_spikes"] + seq["drive_spikes"])

    def test_compose_is_pure_wrt_memory_storage_but_drives(self):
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
        self.assertTrue(result["substrate"]["validated"])
        self.assertEqual(tb.memory.memory_versions(), versions_before)
        texts_after = {m.content["text"] for m in
                       tb.memory.hippocampus.memories.values()
                       if m.content.get("kind") == "chat"}
        self.assertEqual(texts_after, texts_before)
        self.assertEqual(pool.patterns, patterns_before)
        self.assertEqual(set(pool.entries), entries_before)
        self.assertGreater(pool.drive_calls, drives_before)

    def test_unknown_cue_drives_nothing(self):
        tb = _taught()
        pool = tb.memory.pool
        drives_before = (pool.drive_calls, pool.drive_spikes_total)
        result = tb.compose("qxzvblorp")
        self.assertEqual(result["mode"], "no_composition")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["novel"])
        self.assertEqual(result["substrate"]["candidates_tried"], 0)
        self.assertFalse(result["substrate"]["validated"])
        self.assertEqual(result["substrate"]["drive_spikes"], 0)
        self.assertEqual((pool.drive_calls, pool.drive_spikes_total),
                         drives_before)

    def test_empty_brain_drives_nothing_and_stays_silent(self):
        tb = TalkableBrain(seed=1)
        pool = tb.memory.pool
        drives_before = (pool.drive_calls, pool.drive_spikes_total)
        result = tb.compose()
        self.assertEqual(result["mode"], "no_composition")
        self.assertEqual(result["substrate"]["candidates_tried"], 0)
        self.assertEqual((pool.drive_calls, pool.drive_spikes_total),
                         drives_before)
        self.assertEqual(tb.say_composed(), "")


class TestSubstrateGate(unittest.TestCase):
    def test_unreachable_pool_threshold_rejects_candidates(self):
        tb = _taught()
        pool = tb.memory.pool
        original = pool.completion_threshold
        pool.completion_threshold = 2.0  # no overlap can reach this
        try:
            drives_before = pool.drive_spikes_total
            result = tb.compose()
        finally:
            pool.completion_threshold = original
        self.assertEqual(result["mode"], "no_composition")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["novel"])
        sub = result["substrate"]
        self.assertFalse(sub["validated"])
        self.assertGreaterEqual(sub["candidates_tried"], 1)
        self.assertLessEqual(sub["candidates_tried"], 4)
        self.assertGreater(sub["drive_spikes"], 0)
        self.assertGreater(pool.drive_spikes_total, drives_before)
        # Sequential evidence is recorded for every tried
        # candidate even when the bag gate fails: each record
        # shows its steps, and the total drive accounts for all.
        self.assertFalse(sub["bag_validated"])
        self.assertEqual(len(sub["candidate_evidence"]),
                         sub["candidates_tried"])
        for record in sub["candidate_evidence"]:
            self.assertFalse(record["bag_validated"])
            self.assertFalse(record["sequential_validated"])
            self.assertFalse(record["validated"])
            self.assertEqual(
                [s["token"] for s in record["sequential"]["steps"]],
                record["tokens"])
        self.assertEqual(
            sub["total_drive_spikes"],
            sum(r["total_drive_spikes"]
                for r in sub["candidate_evidence"]))
        # With the real threshold restored, composition works again.
        again = tb.compose()
        self.assertEqual(again["text"], TEL_NORTH)
        self.assertTrue(again["substrate"]["validated"])


class TestSubstrateSurfaces(unittest.TestCase):
    def test_say_composed_drives_substrate_and_stores_own(self):
        tb = _taught()
        pool = tb.memory.pool
        before = pool.drive_spikes_total
        said = tb.say_composed("telescope")
        self.assertEqual(said, TEL_NORTH)
        self.assertNotIn(said, TAUGHT)
        self.assertGreater(pool.drive_spikes_total, before)
        # Stored own line is never re-offered as novel.
        self.assertEqual(tb.compose("telescope")["text"], "")

    def test_respond_composed_carries_substrate_evidence(self):
        tb = _taught()
        result = tb.respond("telescope compass")
        self.assertEqual(result["mode"], "composed")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertEqual(result["composed"]["sources"], [TEL, COMPASS])
        sub = result["composed"]["substrate"]
        self.assertTrue(sub["validated"])
        self.assertGreater(sub["drive_spikes"], 0)
        self.assertGreater(sub["spiked_units"], 0)
        self.assertEqual(set(sub["token_overlaps"]),
                         {"the", "telescope", "shows", "north"})

    def test_regressions_single_cue_and_stranger(self):
        tb = _taught()
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)
        stranger = tb.respond("qxzvblorp")
        self.assertNotEqual(stranger["mode"], "recall")
        self.assertNotEqual(stranger["mode"], "composed")
        self.assertIsNone(stranger["cue_token"])
        self.assertIsNone(stranger["composed"])

    def test_nibrain_compose_carries_substrate_evidence(self):
        brain = NIBrain(name="substrate_composer")
        brain.hear(TEL)
        brain.hear(COMPASS)
        self.assertIs(brain.network, brain.memory.pool.network)
        before = _pool_neuron_spikes(brain.network)
        result = brain.compose("telescope")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertTrue(result["substrate"]["validated"])
        self.assertGreater(result["substrate"]["drive_spikes"], 0)
        self.assertGreater(_pool_neuron_spikes(brain.network), before)


if __name__ == "__main__":
    unittest.main()
