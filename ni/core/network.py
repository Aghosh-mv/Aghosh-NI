"""
Neural Network - NOT an Artificial Neural Network

A network of spiking neurons connected by plastic synapses.
No layers. No forward pass. Just neurons firing and learning.

Properties:
- Recurrent connections (can loop)
- No designated input/output layers
- Learning happens continuously
- Behavior emerges from dynamics
"""

import random
from typing import Optional
from .neuron import Neuron, Spike
from .synapse import Synapse, SynapseType


class NeuralNetwork:
    """
    A spiking neural network.

    Not a feedforward network. Not a transformer.
    A recurrent, plastic, spiking network.

    Synaptic transmission is scaled by ``synaptic_gain`` (mV per unit
    weight): synapse weights live in [0, 1] while membrane potentials
    are in mV, so a weight of 0.5 should deliver roughly an EPSP of
    ~10 mV in one step if the pre-neuron just fired.
    """

    synaptic_gain = 20.0

    def __init__(self):
        self.neurons: dict[str, Neuron] = {}
        self.synapses: dict[str, Synapse] = {}
        self.time = 0.0
        self.dt = 1.0  # Time step in ms
        # Queued external current, applied exactly once by the next
        # step() (previously stimulate() drove the neuron directly
        # AND step() drove it again: double-drive).
        self._pending: dict[str, float] = {}

        # Global state
        self.total_spikes = 0
        self.average_firing_rate = 0.0
        self.network_activity = 0.0

    def add_neuron(self, neuron_id: str, **kwargs) -> Neuron:
        """Add a neuron to the network."""
        neuron = Neuron(neuron_id=neuron_id, **kwargs)
        self.neurons[neuron_id] = neuron
        return neuron

    def add_synapse(
        self,
        pre_id: str,
        post_id: str,
        weight: float = 0.5,
        synapse_type: SynapseType = SynapseType.EXCITATORY,
    ) -> Synapse:
        """Connect two neurons."""
        if pre_id not in self.neurons:
            raise ValueError(f"Pre-synaptic neuron {pre_id} not found")
        if post_id not in self.neurons:
            raise ValueError(f"Post-synaptic neuron {post_id} not found")

        synapse_id = f"{pre_id}->{post_id}"

        # Check if connection already exists
        if synapse_id in self.synapses:
            return self.synapses[synapse_id]

        synapse = Synapse(
            pre_id=pre_id,
            post_id=post_id,
            weight=weight,
            synapse_type=synapse_type,
        )

        self.synapses[synapse_id] = synapse
        self.neurons[pre_id].outgoing.append((post_id, weight))
        self.neurons[post_id].incoming.append((pre_id, weight))

        return synapse

    def connect_mutual(
        self,
        id_a: str,
        id_b: str,
        weight: float = 0.5,
        synapse_type: SynapseType = SynapseType.EXCITATORY,
    ):
        """Create bidirectional connection."""
        self.add_synapse(id_a, id_b, weight, synapse_type)
        self.add_synapse(id_b, id_a, weight, synapse_type)

    def build_recurrent(self, n_hidden: int = 32, density: float = 0.4,
                        weight: float = 0.02, seed: int = 42) -> list[str]:
        """Create a seeded recurrent hidden pool.

        Every hidden neuron connects to every other hidden neuron with
        probability ``density``. This is what makes STDP able to learn:
        without synapses, neurons are isolated and nothing can change.
        Returns the pool ids (``hidden_0`` ... ``hidden_{n-1}``).
        """
        rng = random.Random(seed)
        pool = []
        for i in range(n_hidden):
            nid = f"hidden_{i}"
            self.add_neuron(nid)
            pool.append(nid)
        for i, pre in enumerate(pool):
            for j, post in enumerate(pool):
                if i == j:
                    continue
                if rng.random() < density:
                    self.add_synapse(pre, post, weight=weight)
        return pool

    def connect_input_to_pool(self, input_id: str, pool: list[str],
                              weight: float = 0.5):
        """Wire a sensory input neuron into every neuron in ``pool``."""
        if input_id not in self.neurons:
            raise ValueError(f"Input neuron {input_id} not found")
        for post in pool:
            self.add_synapse(input_id, post, weight=weight)

    def stimulate(self, neuron_id: str, current: float):
        """Queue external current for this neuron.

        The queued current is applied exactly once by the next
        ``step()``; it does not drive the neuron immediately.
        """
        if neuron_id in self.neurons:
            self._pending[neuron_id] = self._pending.get(neuron_id, 0.0) + current

    def step(self) -> list[Spike]:
        """
        Advance network by one time step.
        Returns list of spikes that occurred.
        """
        self.time += self.dt
        all_spikes = []
        # Snapshot spiking state up front so updates within this step
        # do not depend on dict iteration order.
        recently_spiked = {
            nid for nid, n in self.neurons.items()
            if n.time_since_spike < 1.5
        }

        pending, self._pending = self._pending, {}

        # 1. Each neuron updates based on inputs
        for neuron in self.neurons.values():
            neuron.sim_ms = self.time
            neuron.use_sim_time = True
            # Queued external input, applied once.
            total_input = pending.pop(neuron.id, 0.0)
            # Synaptic input from recently spiked pre-neurons.
            for pre_id, _ in neuron.incoming:
                if pre_id not in recently_spiked:
                    continue
                syn = self.synapses.get(f"{pre_id}->{neuron.id}")
                if syn is not None:
                    total_input += syn.transmit() * self.synaptic_gain

            # Update membrane potential
            spiked = neuron.receive_input(total_input, self.dt)

            if spiked:
                spike = neuron.get_spike()
                if spike:
                    all_spikes.append(spike)
                    self.total_spikes += 1

                    # STDP: this neuron fired AFTER its pre-neurons.
                    for pre_id, _ in neuron.incoming:
                        syn = self.synapses.get(f"{pre_id}->{neuron.id}")
                        if syn is not None:
                            syn.receive_post_spike(now_ms=self.time)
                    # STDP: this neuron fired BEFORE its post-neurons
                    # (handled when they fire, via their receive_post);
                    # notify outgoing synapses of the pre-spike too.
                    for post_id, _ in neuron.outgoing:
                        syn = self.synapses.get(f"{neuron.id}->{post_id}")
                        if syn is not None:
                            syn.receive_pre_spike(now_ms=self.time)

        # 2. Prune old spike traces. Synapses with empty traces stay
        # empty under pruning, so skipping them is semantically
        # identical and keeps step() usable on large unified pools
        # where most synapses have never carried a spike.
        for syn in self.synapses.values():
            if syn.trace.pre_spikes or syn.trace.post_spikes:
                syn.trace.prune(max_age_ms=100.0, now_ms=self.time)

        # 3. Update network statistics
        active_neurons = sum(1 for n in self.neurons.values() if n.time_since_spike < 10.0)
        self.network_activity = active_neurons / max(1, len(self.neurons))
        self.average_firing_rate = self.total_spikes / max(1, self.time)

        return all_spikes

    def get_neuron(self, neuron_id: str) -> Optional[Neuron]:
        return self.neurons.get(neuron_id)

    def get_synapse(self, pre_id: str, post_id: str) -> Optional[Synapse]:
        return self.synapses.get(f"{pre_id}->{post_id}")

    @property
    def neuron_count(self) -> int:
        return len(self.neurons)

    @property
    def synapse_count(self) -> int:
        return len(self.synapses)

    @property
    def average_weight(self) -> float:
        if not self.synapses:
            return 0.0
        return sum(s.weight for s in self.synapses.values()) / len(self.synapses)

    def apply_modulation(self, modulator: str, level: float):
        """Apply neuromodulator to all neurons."""
        for neuron in self.neurons.values():
            neuron.apply_modulation(modulator, level)

    def get_stats(self) -> dict:
        """Get network statistics."""
        strong = sum(1 for s in self.synapses.values() if s.is_strong)
        weak = sum(1 for s in self.synapses.values() if s.is_weak)

        return {
            'neurons': self.neuron_count,
            'synapses': self.synapse_count,
            'activity': self.network_activity,
            'avg_weight': self.average_weight,
            'total_spikes': self.total_spikes,
            'strong_synapses': strong,
            'weak_synapses': weak,
            'time': self.time,
        }

    def __repr__(self):
        return (
            f"NeuralNetwork("
            f"neurons={self.neuron_count}, "
            f"synapses={self.synapse_count}, "
            f"activity={self.network_activity:.3f})"
        )
