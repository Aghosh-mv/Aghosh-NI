import unittest, math
from ni.oscillation.oscillator import OscillationSystem, Oscillation, WaveType

class TestOscillation(unittest.TestCase):
    def test_default_frequencies(self):
        o = OscillationSystem()
        self.assertEqual(o.oscillations[WaveType.DELTA].frequency, 2.0)
        self.assertEqual(o.oscillations[WaveType.THETA].frequency, 6.0)
        self.assertEqual(o.oscillations[WaveType.GAMMA].frequency, 40.0)

    def test_update_advances_phase(self):
        o = OscillationSystem()
        before = o.oscillations[WaveType.ALPHA].phase
        o.update(dt=0.01)
        self.assertGreater(o.oscillations[WaveType.ALPHA].phase, before)

    def test_phase_wraps(self):
        o = OscillationSystem()
        o.update(dt=10.0)
        for osc in o.oscillations.values():
            self.assertGreaterEqual(osc.phase, 0.0)
            self.assertLess(osc.phase, 2 * math.pi)

    def test_value_is_sine_of_phase(self):
        osc = Oscillation(WaveType.ALPHA, frequency=10.0, phase=math.pi / 2, amplitude=2.0)
        self.assertAlmostEqual(osc.value, 2.0)

    def test_in_peak_and_trough(self):
        self.assertTrue(Oscillation(WaveType.ALPHA, 10.0, phase=0.6).in_peak)
        self.assertTrue(Oscillation(WaveType.ALPHA, 10.0, phase=3.8).in_trough)

    def test_set_state_alert_raises_gamma(self):
        o = OscillationSystem(); o.set_state("alert")
        self.assertEqual(o.oscillations[WaveType.GAMMA].amplitude, 1.5)

    def test_gamma_theta_ratio(self):
        o = OscillationSystem()
        o.oscillations[WaveType.GAMMA].amplitude = 2.0
        o.oscillations[WaveType.THETA].amplitude = 1.0
        o.coupling.clear(); o.update(dt=0.0)
        self.assertAlmostEqual(o.get_gamma_theta_ratio(), 2.0)

    def test_coherence_between_zero_and_one(self):
        o = OscillationSystem(); o.update(dt=0.01)
        self.assertGreaterEqual(o.coherence, 0.0); self.assertLessEqual(o.coherence, 1.0)

    def test_get_state_keys(self):
        self.assertIn("GAMMA", OscillationSystem().get_state())

    def test_repr_does_not_crash(self):
        self.assertIn("GAMMA", repr(OscillationSystem()))

if __name__ == "__main__":
    unittest.main()
