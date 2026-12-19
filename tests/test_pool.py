import unittest

from ni.memory.pool import PoolMemory, encode_content
from ni.memory.system import MemorySystem
from ni.brain import NIBrain


class TestPoolEncoding(unittest.TestCase):
    def test_pool_has_256_plus_units(self):
        pool = PoolMemory(pool_size=512)
        self.assertGreaterEqual(pool.pool_size, 256)

    def test_sparse_encoding(self):
        pool = PoolMemory(pool_size=512, winners_per_field=16)
        pattern = pool.encode({"item": "alpha", "position": 0})
        # 2 fields * 16 winners ≈ 32 units, sparse vs 512 pool.
        self.assertGreater(len(pattern), 20)
        self.assertLess(len(pattern), 40)
        self.assertLess(pool.sparsity(pattern), 0.1)

    def test_partial_cue_is_subset_of_full(self):
        full = encode_content({"item": "alpha", "position": 0}, 512, 16)
        cue = encode_content({"item": "alpha"}, 512, 16)
        self.assertTrue(cue.issubset(full))

    def test_deterministic_encoding(self):
        a = encode_content({"item": "alpha", "position": 0}, 512, 16)
        b = encode_content({"item": "alpha", "position": 0}, 512, 16)
        self.assertEqual(a, b)


class TestPoolRecall(unittest.TestCase):
    def _pool(self):
        pool = PoolMemory(pool_size=512)
        pool.store("m1", {"item": "alpha", "position": 0}, emotional_weight=0.9)
        return pool

    def test_full_cue_recalls(self):
        pool = self._pool()
        entry, score, _ = pool.complete({"item": "alpha", "position": 0})
        self.assertIsNotNone(entry)
        self.assertEqual(entry.content, {"item": "alpha", "position": 0})
        self.assertGreaterEqual(score, 0.35)

    def test_pattern_completion_partial_cue(self):
        pool = self._pool()
        # 1 of 2 fields = ~50% cue; completion must give full content.
        entry, score, _ = pool.complete({"item": "alpha"})
        self.assertIsNotNone(entry)
        self.assertEqual(entry.content, {"item": "alpha", "position": 0})

    def test_pattern_completion_30pct_style(self):
        # 3-field memory, 1-field cue is ~33% of the pattern.
        pool = PoolMemory(pool_size=512)
        pool.store("m1", {"item": "zebra", "position": 3, "place": "pond"},
                   emotional_weight=0.9)
        entry, _score, _ = pool.complete({"item": "zebra"})
        self.assertIsNotNone(entry)
        self.assertEqual(entry.content["place"], "pond")

    def test_stranger_returns_none(self):
        pool = self._pool()
        entry, _score, _ = pool.complete({"item": "zzz", "position": 9})
        self.assertIsNone(entry)
        self.assertEqual(pool.recall({"item": "never_seen"}), [])


class TestNoForgetting(unittest.TestCase):
    def test_learn_a_then_b_recall_both(self):
        pool = PoolMemory(pool_size=512)
        pool.store("a1", {"item": "alpha", "position": 0})
        pool.store("a2", {"item": "beta", "position": 1})
        # Learning B must not erase A (sparse codes barely interfere).
        pool.store("b1", {"item": "gamma", "position": 0})
        pool.store("b2", {"item": "delta", "position": 1})

        for word, pos in [("alpha", 0), ("beta", 1), ("gamma", 0), ("delta", 1)]:
            entry, _s, _c = pool.complete({"item": word, "position": pos})
            self.assertIsNotNone(entry, f"forgot {word}")
            self.assertEqual(entry.content["item"], word)

        # Partial cues for both sequences still work.
        self.assertEqual(pool.complete({"item": "alpha"})[0].content["position"], 0)
        self.assertEqual(pool.complete({"item": "gamma"})[0].content["position"], 0)

    def test_memorystsystem_no_forgetting_via_brain(self):
        brain = NIBrain()
        brain.learn_sequence(["one", "two"])
        brain.learn_sequence(["three", "four"])
        # recall_sequence queries full dicts; both sequences must survive.
        self.assertEqual(brain.recall_sequence(["one", "two"])["recall_count"], 2)
        self.assertEqual(brain.recall_sequence(["three", "four"])["recall_count"], 2)


class TestConsolidation(unittest.TestCase):
    def test_consolidate_replays_and_marks(self):
        pool = PoolMemory(pool_size=512)
        pool.store("m1", {"item": "alpha", "position": 0})
        stats = pool.consolidate()
        self.assertEqual(stats["replayed"], 1)
        self.assertGreater(stats["strengthenings"], 0)
        self.assertTrue(pool.entries["m1"].consolidated)

    def test_recall_survives_sleep(self):
        pool = PoolMemory(pool_size=512)
        pool.store("m1", {"item": "alpha", "position": 0})
        pool.consolidate()
        entry, _s, _c = pool.complete({"item": "alpha"})
        self.assertIsNotNone(entry)
        self.assertEqual(entry.content["position"], 0)

    def test_think_replays_and_reports_activity(self):
        brain = NIBrain()
        brain.learn_sequence(["alpha", "beta"])
        out = brain.think(duration_ms=50.0)
        self.assertEqual(out["replayed_memories"], 2)
        self.assertGreater(out["replay_spikes"], 0)
        self.assertGreater(out["activity"], 0.0)
        self.assertIn("pool", out)

    def test_sleep_then_recall(self):
        brain = NIBrain()
        brain.learn_sequence(["alpha", "beta", "gamma"])
        slept = brain.sleep(cycles=1)
        self.assertGreater(slept["replay_spikes"], 0)
        hits = brain.recall_from_partial({"item": "beta"})
        self.assertEqual(hits[0].content, {"item": "beta", "position": 1})


class TestMemorySystemPoolIntegration(unittest.TestCase):
    def test_experience_stores_pool_pattern(self):
        m = MemorySystem()
        m.experience({"item": "x", "position": 0}, emotional_weight=0.9)
        self.assertEqual(len(m.pool.patterns), 1)
        self.assertGreater(m.pool.get_stats()["recurrent_weights"], 0)

    def test_partial_cue_via_memorystsystem(self):
        m = MemorySystem()
        m.experience({"item": "x", "position": 0}, emotional_weight=0.9)
        hits = m.recall_from_cue({"item": "x"})
        self.assertEqual(hits[0].content, {"item": "x", "position": 0})


if __name__ == "__main__":
    unittest.main()
