"""Identity pins for the identical-output speedup (PR #18).

Every optimisation shipped in that PR must be provably a no-op for
behaviour: trace contents after prune, weights/counts/clocks after
zero-plasticity STDP calls, step() spike/potential outcomes, and
_parse_pool_id results (cache included) all match the pre-change
semantics exactly. These tests pin the mechanisms, not timings.
"""
import math
import unittest

from ni.core.network import NeuralNetwork
from ni.core.synapse import Synapse, SynapticTrace, SynapseType
from ni.memory.pool import _PARSE_POOL_ID_CACHE, _parse_pool_id


class TestPruneIdentity(unittest.TestCase):
    def test_fresh_entries_all_kept(self):
        trace = SynapticTrace(pre_spikes=[90.0, 95.0, 99.0], post_spikes=[])
        trace.prune(max_age_ms=100.0, now_ms=100.0)
        self.assertEqual(trace.pre_spikes, [90.0, 95.0, 99.0])

    def test_stale_removed_fresh_kept_order_preserved(self):
        trace = SynapticTrace(pre_spikes=[99.0, 0.0, 50.0], post_spikes=[100.0])
        trace.prune(max_age_ms=100.0, now_ms=100.0)
        # t=0 is exactly at the boundary: now - t < max_age is False.
        self.assertEqual(trace.pre_spikes, [99.0, 50.0])
        self.assertEqual(trace.post_spikes, [100.0])

    def test_unsorted_mixed_list_full_filter(self):
        trace = SynapticTrace(pre_spikes=[95.0, 10.0, 99.0, 0.0], post_spikes=[])
        trace.prune(max_age_ms=100.0, now_ms=100.0)
        # 10.0 is 90ms old (kept); only the boundary 0.0 drops.
        self.assertEqual(trace.pre_spikes, [95.0, 10.0, 99.0])

    def test_empty_traces_no_error(self):
        trace = SynapticTrace()
        trace.prune(max_age_ms=100.0, now_ms=1000.0)
        self.assertEqual(trace.pre_spikes, [])
        self.assertEqual(trace.post_spikes, [])


class TestZeroPlasticityIdentity(unittest.TestCase):
    def test_strengthen_zero_plasticity_weight_unchanged_count_moves(self):
        s = Synapse("a", "b", weight=0.5, plasticity_rate=0.0)
        s._strengthen(5.0)
        self.assertEqual(s.weight, 0.5)
        self.assertEqual(s.strengthen_count, 1)
        self.assertGreater(s.last_plasticity_time, 0.0)

    def test_weaken_zero_plasticity_weight_unchanged_count_moves(self):
        s = Synapse("a", "b", weight=0.5, plasticity_rate=0.0)
        s._weaken(5.0)
        self.assertEqual(s.weight, 0.5)
        self.assertEqual(s.weaken_count, 1)
        self.assertGreater(s.last_plasticity_time, 0.0)

    def test_inhibitory_zero_plasticity_weight_unchanged(self):
        s = Synapse("a", "b", weight=0.5, plasticity_rate=0.0,
                    synapse_type=SynapseType.INHIBITORY)
        s._strengthen(5.0)
        s._weaken(5.0)
        self.assertEqual(s.weight, 0.5)
        self.assertEqual(s.strengthen_count, 1)
        self.assertEqual(s.weaken_count, 1)

    def test_zero_plasticity_out_of_bounds_still_clamps(self):
        # Outside [weight_min, weight_max] the fast path must not
        # apply: the original clamp runs and pulls weight to max.
        s = Synapse("a", "b", weight=1.5, plasticity_rate=0.0)
        s._strengthen(5.0)
        self.assertEqual(s.weight, 1.0)
        self.assertEqual(s.strengthen_count, 1)

    def test_zero_weight_takes_original_path(self):
        s = Synapse("a", "b", weight=-0.0, plasticity_rate=0.0)
        s._strengthen(5.0)
        # Original arithmetic: -0.0 + 0.0 == +0.0.
        self.assertEqual(s.weight, 0.0)
        self.assertEqual(math.copysign(1.0, s.weight), 1.0)
        self.assertEqual(s.strengthen_count, 1)

    def test_nonzero_plasticity_still_changes_weight(self):
        s = Synapse("a", "b", weight=0.5, plasticity_rate=1.0)
        before = s.weight
        s._strengthen(5.0)
        self.assertGreater(s.weight, before)
        s._weaken(5.0)
        self.assertEqual(s.strengthen_count, 1)
        self.assertEqual(s.weaken_count, 1)


class TestStepIdentity(unittest.TestCase):
    def test_tiny_network_deterministic_outcome(self):
        net = NeuralNetwork()
        net.add_neuron("a")
        net.add_neuron("b")
        net.add_neuron("c")
        net.add_synapse("a", "b", weight=1.0)
        net.add_synapse("b", "c", weight=1.0)
        net.add_synapse("a", "c", weight=0.5)
        net.stimulate("a", 100.0)
        seen = []
        for _ in range(6):
            for spike in net.step():
                seen.append(spike.neuron_id)
        self.assertEqual(seen, GOLDEN_SPIKES)
        self.assertEqual(net.total_spikes, GOLDEN_TOTAL)
        potentials = {nid: net.neurons[nid].potential for nid in ("a", "b", "c")}
        self.assertEqual(potentials, GOLDEN_POTENTIALS)


# Golden step outcome captured from the pre-change code (HEAD at
# PR #17 merge) and verified byte-identical on the patched code.
GOLDEN_SPIKES = ['a', 'b', 'c']
GOLDEN_TOTAL = 3
GOLDEN_POTENTIALS = {
    'a': -74.07253125000001,
    'b': -74.28687500000001,
    'c': -74.5125,
}


class TestParsePoolIdIdentity(unittest.TestCase):
    def test_equivalence_table(self):
        cases = [
            ("pool_17", 17),
            ("pool_0", 0),
            ("pool_001", 1),
            ("hidden_1", None),
            ("pool_", None),
            ("pool_1a", None),
            ("xpool_1", None),
            (None, None),
            (17, None),
            (1.5, None),
        ]
        for value, expected in cases:
            self.assertEqual(_parse_pool_id(value), expected, repr(value))
            # Second call hits the cache for hashable inputs and
            # must return the identical result.
            self.assertEqual(_parse_pool_id(value), expected, repr(value))

    def test_unhashable_input_returns_none_without_crashing(self):
        self.assertIsNone(_parse_pool_id(["pool_1"]))
        self.assertIsNone(_parse_pool_id({"pool_1": 1}))

    def test_cache_is_bounded(self):
        saved = dict(_PARSE_POOL_ID_CACHE)
        try:
            _PARSE_POOL_ID_CACHE.clear()
            for i in range(9000):
                _parse_pool_id(f"pool_x{i}")
            self.assertLessEqual(len(_PARSE_POOL_ID_CACHE), 8192)
        finally:
            _PARSE_POOL_ID_CACHE.clear()
            _PARSE_POOL_ID_CACHE.update(saved)


if __name__ == "__main__":
    unittest.main()
