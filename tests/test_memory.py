import unittest
from ni.memory.system import MemorySystem, Hippocampus, Neocortex, Cerebellum, WorkingMemory

class TestMemory(unittest.TestCase):
    def test_low_weight_not_encoded(self):
        m = MemorySystem()
        self.assertIsNone(m.experience({"item": "x"}, emotional_weight=0.1))

    def test_encode_and_recall_exact(self):
        m = MemorySystem()
        m.experience({"item": "x", "position": 0}, emotional_weight=0.9)
        hits = m.recall({"item": "x", "position": 0})
        self.assertEqual(hits[0].content, {"item": "x", "position": 0})

    def test_recall_unknown_returns_empty(self):
        m = MemorySystem()
        m.experience({"item": "x", "position": 0}, emotional_weight=0.9)
        self.assertEqual(m.recall({"item": "zzz", "position": 9}), [])

    def test_recall_ranks_best_match_first(self):
        m = MemorySystem()
        m.experience({"item": "x", "position": 0}, emotional_weight=0.9)
        m.experience({"item": "y", "position": 1}, emotional_weight=0.9)
        hits = m.recall({"item": "x", "position": 0})
        self.assertEqual(hits[0].content["item"], "x")

    def test_neocortex_concept_after_repetition(self):
        nc = Neocortex()
        for _ in range(3):
            nc.learn_from_episode(type("E", (), {"content": {"item": "cat"},
                                                 "timestamp": 0.0})())
        self.assertIsNotNone(nc.query("cat"))

    def test_cerebellum_practice_improves(self):
        c = Cerebellum(); c.learn_procedure("p", [{"a": 1}])
        before = c.proficiency["p"]
        c.practice("p", success=True)
        self.assertGreater(c.proficiency["p"], before)

    def test_cerebellum_automatic_after_many_practices(self):
        c = Cerebellum(); c.learn_procedure("p", [{"a": 1}])
        for _ in range(30):
            c.practice("p", success=True)
        self.assertTrue(c.is_automatic("p"))

    def test_working_memory_capacity_pops_oldest(self):
        wm = WorkingMemory(capacity=3)
        for i in range(5):
            wm.add({"i": i})
        self.assertEqual(len(wm.items), 3)
        self.assertEqual(wm.items[0], {"i": 2})

    def test_working_memory_utilization(self):
        wm = WorkingMemory(capacity=4); wm.add({"a": 1})
        self.assertAlmostEqual(wm.utilization, 0.25)

    def test_consolidate_force_strengthens(self):
        h = Hippocampus()
        mem = h.encode({"item": "x"}, emotional_weight=0.8)
        mem.strength = 0.6
        h.consolidate()
        self.assertGreater(mem.strength, 0.6)

if __name__ == "__main__":
    unittest.main()
