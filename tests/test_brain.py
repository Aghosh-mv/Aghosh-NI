import unittest
import ni
from ni.brain import NIBrain, stable_encode

class TestBrain(unittest.TestCase):
    def test_package_version(self):
        self.assertEqual(ni.__version__, "0.15.0")

    def test_stable_encode_deterministic(self):
        self.assertEqual(stable_encode("alpha"), stable_encode("alpha"))
        self.assertNotEqual(stable_encode("alpha"), stable_encode("beta"))

    def test_stable_encode_in_unit_interval(self):
        v = stable_encode("anything")
        self.assertGreaterEqual(v, 0.0); self.assertLess(v, 1.0)

    def test_brain_has_recurrent_synapses(self):
        b = NIBrain()
        self.assertGreater(b.network.synapse_count, 32)
        # Unified substrate: the 32-neuron hidden core and the
        # 512 pool units are neurons in ONE shared network from
        # construction (previously the pool was a separate abstract
        # weight matrix and this count was exactly 32).
        self.assertEqual(b.network.neuron_count, 32 + b.memory.pool.pool_size)
        self.assertIs(b.network, b.memory.pool.network)
        b.perceive({"item": "x", "position": 0})
        self.assertGreater(b.network.neuron_count, 32 + b.memory.pool.pool_size)  # sensory inputs wired in

    def test_perceive_processes_and_encodes(self):
        b = NIBrain()
        r = b.perceive({"item": "alpha", "position": 0})
        self.assertEqual(r["status"], "processed")
        self.assertTrue(r["memory_encoded"])
        self.assertGreater(r["spike_count"], 0)

    def test_learn_and_recall_sequence(self):
        b = NIBrain()
        b.learn_sequence(["one", "two", "three"])
        out = b.recall_sequence(["one", "two", "three"])
        self.assertEqual(out["recall_count"], 3)

    def test_recall_sequence_rejects_missing_item(self):
        b = NIBrain()
        b.learn_sequence(["one", "two"])
        out = b.recall_sequence(["one", "missing"])
        self.assertEqual(out["recalled"], ["one"])

    def test_think_runs_without_input(self):
        b = NIBrain()
        out = b.think(duration_ms=20.0)
        self.assertIn("spikes", out); self.assertIn("oscillations", out)

    def test_get_state_has_core_keys(self):
        b = NIBrain()
        state = b.get_state()
        for key in ("network", "memory", "emotions", "oscillations", "attention"):
            self.assertIn(key, state)

if __name__ == "__main__":
    unittest.main()
