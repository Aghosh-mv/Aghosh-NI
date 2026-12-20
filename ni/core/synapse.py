"""
Synapse - The Connection That Learns

Not a weight matrix. Not a linear layer.
A biological synapse that changes based on spike timing.

Implements STDP (Spike-Timing-Dependent Plasticity):
- Pre before post → STRENGTHEN (causality detected)
- Post before pre → WEAKEN (anti-causality)
- This is HOW the brain learns causation
"""

import time
import math
from dataclasses import dataclass
from enum import Enum, auto


class SynapseType(Enum):
    EXCITATORY = auto()  # Glutamate - makes target fire more
    INHIBITORY = auto()  # GABA - makes target fire less
    MODULATORY = auto()  # Dopamine/Serotonin - changes learning


@dataclass
class SynapticTrace:
    """History of spikes for STDP calculation."""
    pre_spikes: list[float] = None   # Timestamps of pre-synaptic spikes
    post_spikes: list[float] = None  # Timestamps of post-synaptic spikes

    def __post_init__(self):
        if self.pre_spikes is None:
            self.pre_spikes = []
        if self.post_spikes is None:
            self.post_spikes = []

    def prune(self, max_age_ms: float = 100.0, now_ms: float = None):
        """Remove old spikes beyond STDP window.

        ``now_ms`` must be supplied when traces hold simulated-clock
        timestamps (as they do inside NeuralNetwork): pruning against
        the wall clock deleted every simulated spike on the first step.
        """
        now = now_ms if now_ms is not None else time.time() * 1000
        # Fast path (output-identical): now - t is largest at the
        # smallest t, so if the oldest entry is still fresh every
        # entry is fresh and the filter below would keep the whole
        # list. Only rebuild when something is actually stale.
        if self.pre_spikes and now - min(self.pre_spikes) >= max_age_ms:
            self.pre_spikes = [t for t in self.pre_spikes if now - t < max_age_ms]
        if self.post_spikes and now - min(self.post_spikes) >= max_age_ms:
            self.post_spikes = [t for t in self.post_spikes if now - t < max_age_ms]


class Synapse:
    """
    A biological synapse with STDP learning.

    Properties:
    - Weight (connection strength)
    - Plasticity (how much it can change)
    - Type (excitatory/inhibitory/modulatory)
    - STDP parameters (learning rules)
    """

    def __init__(
        self,
        pre_id: str,
        post_id: str,
        weight: float = 0.5,
        synapse_type: SynapseType = SynapseType.EXCITATORY,
        # STDP parameters
        A_plus: float = 0.01,      # LTP amplitude
        A_minus: float = 0.012,    # LTD amplitude (slightly stronger)
        tau_plus: float = 20.0,    # LTP time constant (ms)
        tau_minus: float = 20.0,   # LTD time constant (ms)
        # Plasticity limits
        weight_min: float = 0.0,
        weight_max: float = 1.0,
        plasticity_rate: float = 1.0,
    ):
        self.pre_id = pre_id
        self.post_id = post_id
        self.type = synapse_type

        # Weight (connection strength)
        self.weight = weight
        self.weight_min = weight_min
        self.weight_max = weight_max

        # STDP parameters
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus

        # Plasticity control
        self.plasticity_rate = plasticity_rate
        self.age = 0.0  # Synapses that are used more stay strong

        # Spike history for STDP
        self.trace = SynapticTrace()

        # Statistics
        self.strengthen_count = 0
        self.weaken_count = 0
        self.last_plasticity_time = 0.0

    def receive_pre_spike(self, now_ms: float = None):
        """Called when pre-synaptic neuron fires (nearest-neighbour STDP).

        If the post neuron fired strictly before this pre-spike, that
        is anti-causality → WEAKEN, once, against the nearest post spike.
        A same-timestamp post spike is ambiguous (discretised step), so
        dt == 0 neither strengthens nor weakens here.
        """
        now = now_ms if now_ms is not None else time.time() * 1000
        self.trace.pre_spikes.append(now)
        if self.trace.post_spikes:
            dt = now - max(self.trace.post_spikes)
            if 0 < dt < self.tau_minus * 5:
                self._weaken(dt)

    def receive_post_spike(self, now_ms: float = None):
        """Called when post-synaptic neuron fires (nearest-neighbour STDP).

        If the pre neuron fired before this post-spike → STRENGTHEN,
        once, against the nearest pre spike. dt == 0 counts: two neurons
        firing in the same discretised step with pre processed first is
        the only same-step order this network can represent, and the
        old strict ``0 < dt`` check made that case unlearnable.
        """
        now = now_ms if now_ms is not None else time.time() * 1000
        self.trace.post_spikes.append(now)
        if self.trace.pre_spikes:
            dt = now - max(self.trace.pre_spikes)
            if 0 <= dt < self.tau_plus * 5:
                self._strengthen(dt)
        self.trace.prune(max_age_ms=self.tau_plus * 5, now_ms=now)

    def _strengthen(self, dt: float):
        """Strengthen synapse (LTP)."""
        # Zero-plasticity fast path (output-identical): with
        # plasticity_rate == 0 the computed dw is +/-0.0, and for a
        # non-zero weight inside [weight_min, weight_max] adding it
        # and clamping returns the weight unchanged. Count and clock
        # still move exactly as before. The weight != 0 guard keeps
        # the -0.0 sign edge on the original path.
        if (self.plasticity_rate == 0.0 and self.weight != 0.0
                and self.weight_min <= self.weight <= self.weight_max):
            self.strengthen_count += 1
            self.last_plasticity_time = time.time() * 1000
            return
        # STDP rule: strength increases when pre fires before post
        dw = self.A_plus * math.exp(-dt / self.tau_plus)

        # Apply plasticity modulation
        dw *= self.plasticity_rate

        # Inhibitory synapses get weaker when strengthened (counterintuitive but correct)
        if self.type == SynapseType.INHIBITORY:
            dw = -dw

        self.weight = min(self.weight_max, self.weight + dw)
        self.strengthen_count += 1
        self.last_plasticity_time = time.time() * 1000

    def _weaken(self, dt: float):
        """Weaken synapse (LTD)."""
        # Zero-plasticity fast path (output-identical); see
        # _strengthen. subtracting +/-0.0 from a non-zero in-bounds
        # weight and clamping is the identity.
        if (self.plasticity_rate == 0.0 and self.weight != 0.0
                and self.weight_min <= self.weight <= self.weight_max):
            self.weaken_count += 1
            self.last_plasticity_time = time.time() * 1000
            return
        # STDP rule: strength decreases when post fires before pre
        dw = self.A_minus * math.exp(-dt / self.tau_minus)

        # Apply plasticity modulation
        dw *= self.plasticity_rate

        # Inhibitory synapses get weaker when weakened (back to normal)
        if self.type == SynapseType.INHIBITORY:
            dw = -dw

        self.weight = max(self.weight_min, self.weight - dw)
        self.weaken_count += 1
        self.last_plasticity_time = time.time() * 1000

    def transmit(self, pre_spike_strength: float = 1.0) -> float:
        """
        Transmit signal across synapse.
        Returns current injected into post-synaptic neuron.
        """
        signal = pre_spike_strength * self.weight

        # Inhibitory synapses subtract current
        if self.type == SynapseType.INHIBITORY:
            signal = -signal

        return signal

    @property
    def plasticity_ratio(self) -> float:
        """How much has this synapse been modified?"""
        total = self.strengthen_count + self.weaken_count
        if total == 0:
            return 0.5  # Neutral
        return self.strengthen_count / total

    @property
    def is_strong(self) -> bool:
        return self.weight > 0.7

    @property
    def is_weak(self) -> bool:
        return self.weight < 0.3

    def __repr__(self):
        type_char = "+" if self.type == SynapseType.EXCITATORY else "-"
        return f"Syn({self.pre_id}→{self.post_id}: w={self.weight:.3f} {type_char})"
