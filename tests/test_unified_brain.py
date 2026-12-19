"""Tests for the unified substrate (feature/unified-brain).

Before this change the 512-unit associative pool was a separate
abstract weight matrix with its own encoding path, next to a
32-neuron spiking network. Now the pool units are neurons
(``pool_0``...) and the pool weights are synapses in the one shared
``NeuralNetwork``, and learn/recall/think/sleep drive those neurons
through ``step()``.

What is proved here:

- one substrate: in a brain, pool neurons and hidden core neurons
  live in the same network object, and pool weights are that
  network's pool->pool synapses (the ``weights`` view reads them
  live; there is no second store);
- pool -> spiking: storing / completing / replaying a pattern
  fires pool neurons in the network (spike counts move);
- spiking -> pool: driving the hidden core fires pool neurons
  through the hidden->pool synapses, and driving pool units fires
  hidden neurons through pool->hidden synapses;
- think()/sleep() replay runs through the substrate
  (``pool_replay_spikes`` > 0, pool spike counts rise);
- snapshot isolation now covers the substrate: a versioned
  snapshot consolidates on its own deep-copied network, and after
  the between-turns swap the brain's network *is* the swapped-in
  pool's network (no stale second network);
- regressions: pattern completion, no forgetting, stranger
  rejection, empty-brain silence, talkable recall.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain
from ni.core.network import NeuralNetwork
from ni.memory.pool import PoolMemory, pool_id
from ni.memory.system import MemorySystem
from ni.memory.versioned import consolidate_snapshot, make_snapshot


def pool_spike_sum(network):
    return sum(n.spike_count for nid, n in network.neurons.items()
               if nid.startswith("pool_"))


def hidden_spike_sum(brain):
    return sum(brain.network.neurons[h].spike_count
               for h in brain.hidden_pool)


class TestOneSubstrate(unittest.TestCase):
    def test_brain_has_one_shared_network(self):
        brain = NIBrain()
        self.assertIs(brain.network, brain.memory.pool.network)
        self.assertIs(brain.memory.network, brain.memory.pool.network)
        # Hidden core + pool units, one network, from construction.
        self.assertEqual(brain.network.neuron_count,
                         len(brain.hidden_pool) + brain.memory.pool.pool_size)
        for nid in (pool_id(0), pool_id(brain.memory.pool.pool_size - 1)):
            self.assertIsNotNone(brain.network.get_neuron(nid))
        for h in brain.hidden_pool:
            self.assertIsNotNone(brain.network.get_neuron(h))

    def test_standalone_pool_owns_a_spiking_network(self):
        pool = PoolMemory(pool_size=256)
        self.assertIsInstance(pool.network, NeuralNetwork)
        self.assertEqual(pool.network.neuron_count, 256)

    def test_pool_weights_are_network_synapses(self):
        pool = PoolMemory(pool_size=256)
        pool.store("m1", {"item": "alpha", "position": 0},
                   emotional_weight=0.9)
        # Every recurrent pool weight is a pool->pool Synapse in the
        # network, and the count agrees with the synapse store.
        in_store = sum(
            1 for s in pool.network.synapses.values()
            if s.pre_id.startswith("pool_") and s.post_id.startswith("pool_"))
        self.assertGreater(in_store, 0)
        self.assertEqual(pool.get_stats()["recurrent_weights"], in_store)
        # The weights view reads those same synapse objects live.
        pattern = sorted(pool.patterns["m1"])
        i, j = pattern[0], pattern[1]
        syn = pool.network.get_synapse(pool_id(i), pool_id(j))
        self.assertIsNotNone(syn)
        self.assertEqual(pool.weights[j][i], syn.weight)
        # Pool synapses learn by the Hebbian store/consolidate rule.
        self.assertEqual(syn.plasticity_rate, 0.0)


class TestPoolDrivesSpiking(unittest.TestCase):
    def test_store_fires_pool_neurons(self):
        pool = PoolMemory(pool_size=256)
        self.assertEqual(pool_spike_sum(pool.network), 0)
        pool.store("m1", {"item": "alpha", "position": 0},
                   emotional_weight=0.9)
        self.assertGreater(pool_spike_sum(pool.network), 0)
        self.assertGreater(pool.drive_spikes_total, 0)
        self.assertGreater(pool.get_stats()["drive_spikes"], 0)

    def test_complete_drives_network_and_completes(self):
        pool = PoolMemory(pool_size=256)
        pool.store("m1", {"item": "alpha", "position": 0},
                   emotional_weight=0.9)
        spikes_before = pool.network.total_spikes
        entry, score, _completed = pool.complete({"item": "alpha"})
        self.assertIsNotNone(entry)
        self.assertEqual(entry.content, {"item": "alpha", "position": 0})
        # Recall actually ran the cue through the spiking network.
        self.assertGreater(pool.network.total_spikes, spikes_before)

    def test_stranger_still_rejected(self):
        pool = PoolMemory(pool_size=256)
        pool.store("m1", {"item": "alpha", "position": 0},
                   emotional_weight=0.9)
        entry, _score, _c = pool.complete({"item": "zzz", "position": 9})
        self.assertIsNone(entry)
        self.assertEqual(pool.recall({"item": "never_seen"}), [])


class TestBidirectionalCoupling(unittest.TestCase):
    def test_perceive_fires_hidden_and_pool(self):
        brain = NIBrain()
        brain.perceive({"item": "alpha", "position": 0})
        self.assertGreater(hidden_spike_sum(brain), 0)
        self.assertGreater(pool_spike_sum(brain.network), 0)

    def test_pool_activity_drives_hidden_core(self):
        brain = NIBrain()
        brain.perceive({"item": "alpha", "position": 0})
        pattern = brain.memory.pool.encode({"item": "alpha", "position": 0})
        before = hidden_spike_sum(brain)
        # Replay the pattern through the substrate for several steps
        # (refractory spacing lets postsynaptic hidden units fire).
        brain.memory.pool.reactivate(pattern, steps=6)
        self.assertGreater(hidden_spike_sum(brain), before)

    def test_hidden_activity_drives_pool(self):
        brain = NIBrain()
        brain.perceive({"item": "alpha", "position": 0})
        before = pool_spike_sum(brain.network)
        for _ in range(6):
            for h in brain.hidden_pool:
                brain.network.stimulate(h, 16.0)
            brain.network.step()
        self.assertGreater(pool_spike_sum(brain.network), before)


class TestThinkSleepThroughSubstrate(unittest.TestCase):
    def test_think_replays_pool_patterns_as_spikes(self):
        brain = NIBrain()
        brain.learn_sequence(["alpha", "beta"])
        pool_before = pool_spike_sum(brain.network)
        drive_before = brain.memory.pool.drive_spikes_total
        out = brain.think(duration_ms=50.0)
        self.assertGreater(out["pool_replay_spikes"], 0)
        self.assertGreater(pool_spike_sum(brain.network), pool_before)
        self.assertGreater(brain.memory.pool.drive_spikes_total, drive_before)

    def test_sleep_then_partial_cue_still_completes(self):
        brain = NIBrain()
        brain.learn_sequence(["alpha", "beta", "gamma"])
        slept = brain.sleep(cycles=1)
        self.assertGreater(slept["pool_replay_spikes"], 0)
        self.assertGreater(slept["pool"]["drive_spikes"], 0)
        hits = brain.recall_from_partial({"item": "beta"})
        self.assertEqual(hits[0].content, {"item": "beta", "position": 1})


class TestSnapshotCoversSubstrate(unittest.TestCase):
    def test_snapshot_consolidates_on_its_own_network(self):
        ms = MemorySystem()
        ms.experience({"item": "alpha", "position": 0},
                      emotional_weight=0.9)
        live_drive = ms.pool.drive_spikes_total
        snap = make_snapshot(ms)
        self.assertIsNot(snap.network, ms.network)
        consolidate_snapshot(snap)
        # Replay happened on the snapshot's copied substrate...
        self.assertGreater(snap.pool.drive_spikes_total, 0)
        # ...and the live pool/network were not driven by it.
        self.assertEqual(ms.pool.drive_spikes_total, live_drive)

    def test_swap_rebinds_brain_to_swapped_substrate(self):
        tb = TalkableBrain(seed=42)
        tb.hear("i like rainroot games")
        self.assertTrue(tb.start_background_consolidation()["started"])
        tb.hear("the telescope shows rings")  # tail during consolidation
        self.assertTrue(tb.wait_background(30))
        result = tb.respond("telescope?")
        self.assertTrue(result["swap"]["applied"])
        self.assertEqual(result["mode"], "recall")
        self.assertEqual(result["text"], "the telescope shows rings")
        # After the swap there is still exactly one substrate and
        # the brain perceives through the swapped-in one.
        self.assertIs(tb.brain.network, tb.memory.pool.network)
        self.assertIsNotNone(tb.brain.network.get_neuron(pool_id(0)))
        # New learning drives spikes on the (new) brain network.
        before = pool_spike_sum(tb.brain.network)
        tb.hear("the compass points north")
        self.assertGreater(pool_spike_sum(tb.brain.network), before)
        # Pre-swap learning survived the swap too.
        again = tb.respond("rainroot?")
        self.assertEqual(again["mode"], "recall")
        self.assertEqual(again["text"], "i like rainroot games")


class TestRegressions(unittest.TestCase):
    def test_no_forgetting_full_and_partial(self):
        brain = NIBrain()
        brain.perceive({"item": "alpha", "position": 0})
        brain.learn_sequence(["one", "two", "three"])
        self.assertEqual(brain.recall_sequence(["one", "two", "three"])["recalled"],
                         ["one", "two", "three"])
        self.assertEqual(brain.recall_from_partial({"item": "alpha"})[0].content,
                         {"item": "alpha", "position": 0})

    def test_stranger_no_fake_recall_at_brain_level(self):
        brain = NIBrain()
        brain.learn_sequence(["one", "two"])
        self.assertEqual(brain.recall_from_partial({"item": "never_seen"}), [])

    def test_empty_talkable_brain_stays_silent(self):
        tb = TalkableBrain()
        self.assertEqual(tb.say(), "")
        result = tb.respond("hello anyone there")
        self.assertEqual(result["mode"], "no_memory")
        self.assertEqual(result["text"], "")

    def test_talkable_recall_and_stranger_word(self):
        tb = TalkableBrain(seed=42)
        tb.hear("the telescope shows rings")
        hit = tb.respond("telescope?")
        self.assertEqual(hit["mode"], "recall")
        self.assertEqual(hit["text"], "the telescope shows rings")
        miss = tb.respond("qxzvblorp")
        self.assertNotEqual(miss["mode"], "recall")
        self.assertIsNone(miss["cue_token"])


if __name__ == "__main__":
    unittest.main()
