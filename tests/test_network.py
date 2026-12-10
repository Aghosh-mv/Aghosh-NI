import unittest
from ni.core.network import NeuralNetwork

class TestNetwork(unittest.TestCase):
    def test_add_neuron_and_synapse(self):
        net = NeuralNetwork()
        net.add_neuron("a"); net.add_neuron("b")
        net.add_synapse("a", "b", weight=0.5)
        self.assertEqual(net.neuron_count, 2)
        self.assertEqual(net.synapse_count, 1)
        self.assertIsNotNone(net.get_synapse("a", "b"))

    def test_add_synapse_missing_neuron_raises(self):
        net = NeuralNetwork(); net.add_neuron("a")
        with self.assertRaises(ValueError):
            net.add_synapse("a", "missing")

    def test_duplicate_synapse_reused(self):
        net = NeuralNetwork(); net.add_neuron("a"); net.add_neuron("b")
        s1 = net.add_synapse("a", "b"); s2 = net.add_synapse("a", "b")
        self.assertIs(s1, s2); self.assertEqual(net.synapse_count, 1)

    def test_build_recurrent_seeded_and_deterministic(self):
        n1, n2 = NeuralNetwork(), NeuralNetwork()
        pool1 = n1.build_recurrent(n_hidden=8, density=0.5, weight=0.02, seed=1)
        pool2 = n2.build_recurrent(n_hidden=8, density=0.5, weight=0.02, seed=1)
        self.assertEqual(len(pool1), 8)
        self.assertEqual(n1.synapse_count, n2.synapse_count)
        self.assertGreater(n1.synapse_count, 0)
        for sid in n1.synapses:
            pre, post = sid.split("->")
            self.assertNotEqual(pre, post)

    def test_stimulate_is_queued_not_immediate(self):
        net = NeuralNetwork(); net.add_neuron("a")
        net.stimulate("a", 10.0)
        self.assertEqual(net.neurons["a"].potential, -70.0)
        net.step()
        self.assertNotEqual(net.neurons["a"].potential, -70.0)

    def test_stimulate_applied_once_not_double_driven(self):
        net = NeuralNetwork(); net.add_neuron("a")
        net.stimulate("a", 10.0)
        net.step()
        self.assertAlmostEqual(net.neurons["a"].total_input, 10.0)

    def test_step_returns_spikes(self):
        net = NeuralNetwork(); net.add_neuron("a")
        net.stimulate("a", 30.0)
        spikes = net.step()
        self.assertEqual([s.neuron_id for s in spikes], ["a"])
        self.assertEqual(net.total_spikes, 1)

    def test_stdp_learns_in_network(self):
        net = NeuralNetwork(); net.add_neuron("a"); net.add_neuron("b")
        syn = net.add_synapse("a", "b", weight=0.5)
        learned = False
        for _ in range(10):
            net.stimulate("a", 20.0)
            ids = [s.neuron_id for s in net.step()]
            if "a" in ids and "b" in ids and syn.strengthen_count >= 1:
                learned = True
                break
        self.assertTrue(learned)
        self.assertGreater(syn.weight, 0.5)

    def test_connect_input_to_pool(self):
        net = NeuralNetwork(); net.add_neuron("in")
        pool = net.build_recurrent(n_hidden=4, density=0.5, weight=0.02, seed=3)
        net.connect_input_to_pool("in", pool, weight=0.2)
        for node in pool:
            self.assertIsNotNone(net.get_synapse("in", node))

    def test_average_weight(self):
        net = NeuralNetwork(); net.add_neuron("a"); net.add_neuron("b")
        net.add_synapse("a", "b", weight=0.4)
        self.assertAlmostEqual(net.average_weight, 0.4)

if __name__ == "__main__":
    unittest.main()
