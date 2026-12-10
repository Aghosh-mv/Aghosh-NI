import unittest
from ni.core.synapse import Synapse, SynapseType

class TestSynapse(unittest.TestCase):
    def test_transmit_excitatory(self):
        s = Synapse("a", "b", weight=0.5)
        self.assertAlmostEqual(s.transmit(2.0), 1.0)

    def test_transmit_inhibitory_is_negative(self):
        s = Synapse("a", "b", weight=0.5, synapse_type=SynapseType.INHIBITORY)
        self.assertAlmostEqual(s.transmit(2.0), -1.0)

    def test_pre_before_post_strengthens(self):
        s = Synapse("a", "b", weight=0.5)
        s.receive_pre_spike(now_ms=0.0)
        s.receive_post_spike(now_ms=5.0)
        self.assertGreater(s.weight, 0.5)
        self.assertEqual(s.strengthen_count, 1)

    def test_post_before_pre_weakens(self):
        s = Synapse("a", "b", weight=0.5)
        s.receive_post_spike(now_ms=0.0)
        s.receive_pre_spike(now_ms=5.0)
        self.assertLess(s.weight, 0.5)
        self.assertEqual(s.weaken_count, 1)

    def test_same_step_pre_then_post_strengthens(self):
        s = Synapse("a", "b", weight=0.5)
        s.receive_pre_spike(now_ms=10.0)
        s.receive_post_spike(now_ms=10.0)
        self.assertGreater(s.weight, 0.5)

    def test_closer_timing_changes_more(self):
        near = Synapse("a", "b", weight=0.5)
        near.receive_pre_spike(now_ms=0.0); near.receive_post_spike(now_ms=2.0)
        far = Synapse("a", "b", weight=0.5)
        far.receive_pre_spike(now_ms=0.0); far.receive_post_spike(now_ms=40.0)
        self.assertGreater(near.weight, far.weight)

    def test_weight_clamped_at_max(self):
        s = Synapse("a", "b", weight=0.99)
        for i in range(20):
            s.receive_pre_spike(now_ms=float(i * 10))
            s.receive_post_spike(now_ms=float(i * 10 + 1))
        self.assertLessEqual(s.weight, 1.0)

    def test_weight_clamped_at_min(self):
        s = Synapse("a", "b", weight=0.01)
        for i in range(20):
            s.receive_post_spike(now_ms=float(i * 10))
            s.receive_pre_spike(now_ms=float(i * 10 + 1))
        self.assertGreaterEqual(s.weight, 0.0)

    def test_zero_plasticity_rate_means_no_change(self):
        s = Synapse("a", "b", weight=0.5, plasticity_rate=0.0)
        s.receive_pre_spike(now_ms=0.0); s.receive_post_spike(now_ms=5.0)
        self.assertEqual(s.weight, 0.5)

    def test_prune_uses_simulated_clock(self):
        s = Synapse("a", "b", weight=0.5)
        s.receive_pre_spike(now_ms=0.0)
        s.trace.prune(max_age_ms=100.0, now_ms=50.0)
        self.assertEqual(len(s.trace.pre_spikes), 1)
        s.trace.prune(max_age_ms=100.0, now_ms=500.0)
        self.assertEqual(len(s.trace.pre_spikes), 0)

if __name__ == "__main__":
    unittest.main()
