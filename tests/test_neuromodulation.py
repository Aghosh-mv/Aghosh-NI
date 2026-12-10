import unittest
from ni.core.neuromodulation import NeuromodulationSystem, Modulator

class TestNeuromodulation(unittest.TestCase):
    def test_baseline_levels_are_zero(self):
        nm = NeuromodulationSystem()
        for state in nm.modulators.values():
            self.assertEqual(state.level, 0.0)

    def test_release_clamps_to_one(self):
        nm = NeuromodulationSystem()
        nm.release(Modulator.DOPAMINE, 5.0)
        self.assertEqual(nm.modulators[Modulator.DOPAMINE].level, 1.0)

    def test_release_clamps_to_minus_one(self):
        nm = NeuromodulationSystem()
        nm.release(Modulator.DOPAMINE, -5.0)
        self.assertEqual(nm.modulators[Modulator.DOPAMINE].level, -1.0)

    def test_positive_rpe_on_surprise_reward(self):
        nm = NeuromodulationSystem()
        self.assertGreater(nm.compute_reward_prediction_error(10.0), 0.0)

    def test_expected_reward_updates_toward_actual(self):
        nm = NeuromodulationSystem()
        nm.compute_reward_prediction_error(10.0)
        self.assertAlmostEqual(nm.expected_reward, 10.0)

    def test_plasticity_boosted_by_acetylcholine(self):
        nm = NeuromodulationSystem()
        base = nm.get_plasticity_rate()
        nm.release(Modulator.ACETYLCHOLINE, 1.0)
        self.assertGreater(nm.get_plasticity_rate(), base)

    def test_plasticity_suppressed_by_gaba(self):
        nm = NeuromodulationSystem()
        base = nm.get_plasticity_rate()
        nm.release(Modulator.GABA, 1.0)
        self.assertLess(nm.get_plasticity_rate(), base)

    def test_plasticity_rate_stays_in_bounds(self):
        nm = NeuromodulationSystem()
        nm.release(Modulator.ACETYLCHOLINE, 1.0)
        nm.release(Modulator.DOPAMINE, 1.0)
        self.assertLessEqual(nm.get_plasticity_rate(), 2.0)
        nm2 = NeuromodulationSystem(); nm2.release(Modulator.GABA, 1.0)
        self.assertGreaterEqual(nm2.get_plasticity_rate(), 0.1)

    def test_excitability_boosted_by_norepinephrine(self):
        nm = NeuromodulationSystem()
        base = nm.get_excitability()
        nm.release(Modulator.NOREPINEPHRINE, 1.0)
        self.assertGreater(nm.get_excitability(), base)

    def test_decay_moves_toward_baseline(self):
        nm = NeuromodulationSystem()
        nm.release(Modulator.DOPAMINE, 0.8)
        before = nm.modulators[Modulator.DOPAMINE].level
        nm.decay(dt=1.0)
        after = nm.modulators[Modulator.DOPAMINE].level
        self.assertLess(after, before)
        self.assertGreaterEqual(after, 0.0)

if __name__ == "__main__":
    unittest.main()
