import unittest
from ni.core.neuron import Neuron

def sim_neuron(**kw):
    n = Neuron("n1", **kw)
    n.use_sim_time = True
    n.sim_ms = 0.0
    return n

class TestNeuron(unittest.TestCase):
    def test_starts_at_resting(self):
        self.assertEqual(Neuron("n").potential, -70.0)

    def test_strong_input_spikes(self):
        n = sim_neuron()
        self.assertTrue(n.receive_input(30.0, dt=1.0))
        self.assertEqual(n.spike_count, 1)

    def test_weak_input_does_not_spike(self):
        n = sim_neuron()
        self.assertFalse(n.receive_input(5.0, dt=1.0))
        self.assertGreater(n.potential, -70.0)
        self.assertLess(n.potential, -55.0)

    def test_reset_after_spike(self):
        n = sim_neuron()
        n.receive_input(30.0, dt=1.0)
        self.assertEqual(n.potential, -75.0)

    def test_refractory_blocks_second_spike(self):
        n = sim_neuron()
        n.receive_input(30.0, dt=1.0)
        n.sim_ms = 0.5  # still inside the 2 ms refractory window
        self.assertFalse(n.receive_input(30.0, dt=1.0))
        self.assertEqual(n.spike_count, 1)

    def test_leak_decays_toward_resting(self):
        n = sim_neuron()
        n.potential = -60.0
        n.receive_input(0.0, dt=1.0)
        self.assertAlmostEqual(n.potential, -60.5)

    def test_serotonin_raises_threshold(self):
        n = sim_neuron()
        n.apply_modulation("serotonin", 1.0)
        self.assertGreater(n.threshold, -55.0)

    def test_norepinephrine_lowers_threshold(self):
        n = sim_neuron()
        n.apply_modulation("norepinephrine", 1.0)
        self.assertLess(n.threshold, -55.0)

    def test_get_spike_after_firing(self):
        n = sim_neuron()
        n.receive_input(30.0, dt=1.0)
        spike = n.get_spike()
        self.assertIsNotNone(spike)
        self.assertEqual(spike.neuron_id, "n1")

if __name__ == "__main__":
    unittest.main()
