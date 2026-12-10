import unittest
from ni.attention.thalamus import Thalamus, AttentionType

class TestThalamus(unittest.TestCase):
    def test_high_priority_passes(self):
        th = Thalamus()
        self.assertTrue(th.receive_signal("s", {"x": 1}, salience=0.9, relevance=0.9))

    def test_low_priority_inhibited(self):
        th = Thalamus()
        self.assertFalse(th.receive_signal("s", {"x": 1}, salience=0.0, relevance=0.0))

    def test_gate_is_sliding_not_cumulative(self):
        th = Thalamus()
        results = [th.receive_signal("s", {"i": i}, salience=0.9, relevance=0.5)
                   for i in range(6)]
        self.assertTrue(all(results))
        self.assertEqual(len(th.gating.attended), th.gating.capacity)
        contents = [s.content for s in th.gating.attended]
        self.assertNotIn({"i": 0}, contents)   # oldest displaced
        self.assertIn({"i": 5}, contents)       # newest kept

    def test_top_down_weights_relevance_more(self):
        th = Thalamus()
        self.assertTrue(th.receive_signal("s", {"x": 1}, salience=0.2, relevance=1.0,
                                          attention_type=AttentionType.TOP_DOWN))

    def test_bottom_up_weights_salience_more(self):
        th = Thalamus()
        self.assertTrue(th.receive_signal("s", {"x": 1}, salience=1.0, relevance=0.2,
                                          attention_type=AttentionType.BOTTOM_UP))

    def test_current_focus_is_highest_priority(self):
        th = Thalamus()
        th.receive_signal("weak", {"x": 1}, salience=0.4, relevance=0.4)
        th.receive_signal("strong", {"x": 2}, salience=1.0, relevance=1.0)
        self.assertEqual(th.current_focus, "strong")

    def test_no_goals_gives_neutral_relevance(self):
        from ni.attention.thalamus import AttentionSignal
        import time
        th = Thalamus()
        sig = AttentionSignal(source="s", content={"x": 1}, salience=0.5,
                              relevance=0.5, timestamp=time.time())
        self.assertEqual(th.compute_relevance(sig), 0.5)

    def test_goal_overlap_raises_relevance(self):
        th = Thalamus(); th.set_goal({"item": "target"})
        self.assertGreater(th.compute_relevance(
            type("S", (), {"content": {"item": "other"}})()), 0.0)
        self.assertEqual(th.attention_type, AttentionType.TOP_DOWN)

    def test_utilization(self):
        th = Thalamus()
        self.assertEqual(th.gating.utilization, 0.0)
        th.receive_signal("s", {"x": 1}, salience=0.9, relevance=0.9)
        self.assertGreater(th.gating.utilization, 0.0)

    def test_release_attention_clears(self):
        th = Thalamus()
        th.receive_signal("s", {"x": 1}, salience=0.9, relevance=0.9)
        th.release_attention()
        self.assertEqual(len(th.gating.attended), 0)
        self.assertIsNone(th.current_focus)

if __name__ == "__main__":
    unittest.main()
