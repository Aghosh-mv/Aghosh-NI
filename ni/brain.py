"""
NI Brain - The Complete Natural Intelligence System

NOT a chatbot. NOT an LLM wrapper.
A system made of brain mechanisms that LEARNS and THINKS through those mechanisms.

Clean loop (the revival/foundation rewrite):
    perceive input
      -> attention (thalamus gates it)
      -> network (recurrent spiking neurons, STDP)
      -> modulate (neuromodulators change plasticity/excitability)
      -> remember (emotional weight decides what gets encoded)

Components:
- NeuralNetwork: Spiking neurons + Hebbian synapses (recurrent pool)
- NeuromodulationSystem: Dopamine, serotonin, etc.
- OscillationSystem: Gamma/theta timing
- EmotionalSystem: Importance weighting
- MemorySystem: Hippocampus + Neocortex + Cerebellum
- Thalamus: Attention routing

Behavior EMERGES from mechanisms interacting.
No central controller. No token prediction.
"""

import hashlib
import random
import time

from .core.network import NeuralNetwork
from .core.neuromodulation import NeuromodulationSystem, Modulator
from .oscillation.oscillator import OscillationSystem
from .emotion.amygdala import EmotionalSystem, EmotionType
from .memory.system import MemorySystem
from .attention.thalamus import Thalamus, AttentionSignal


def stable_encode(value) -> float:
    """Map a value to a stable float in [0, 1].

    Uses SHA-256 instead of Python's ``hash()``, which is randomised
    per process (PYTHONHASHSEED) and therefore changed every run.
    """
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 2**32


class NIBrain:
    """
    The Natural Intelligence Brain.

    This is not a language model. This is a brain.
    It thinks through mechanisms, not token prediction.
    """

    @property
    def network(self):
        """The brain's one spiking network (the unified substrate).

        Delegates to the memory pool's network, so when a versioned
        snapshot swap replaces the pool between turns, the brain
        automatically perceives/thinks through the swapped-in
        network -- there is never a stale second network.
        """
        mem = self.__dict__.get("memory")
        if mem is not None:
            return mem.network
        return self.__dict__["_network"]

    @network.setter
    def network(self, value):
        self.__dict__["_network"] = value
        mem = self.__dict__.get("memory")
        if mem is not None:
            mem.network = value

    def __init__(self, name: str = "ni_brain", n_hidden: int = 32,
                 seed: int = 42):
        self.name = name
        self.born_at = time.time()

        # Core systems, on ONE unified spiking substrate: the
        # memory pool's 512 units are neurons in the same network
        # as the hidden recurrent core, and pool weights are that
        # network's synapses (see ni/memory/pool.py). Sensory
        # inputs drive the hidden core; the hidden core and the
        # pool are wired to each other below, so activity crosses
        # both ways through ordinary synapses.
        self._network = NeuralNetwork()
        self.neuromodulation = NeuromodulationSystem()
        self.oscillations = OscillationSystem()
        self.emotions = EmotionalSystem()
        self.memory = MemorySystem(network=self._network)
        self.thalamus = Thalamus()

        # Recurrent hidden pool: without these synapses the network
        # is a bag of isolated neurons and STDP cannot learn anything.
        self.hidden_pool = self._network.build_recurrent(
            n_hidden=n_hidden, density=0.3, weight=0.02, seed=seed,
        )
        self._wire_hidden_pool(seed)

        # State
        self.awake = True
        self.consciousness_level = 0.5  # 0 = unconscious, 1 = fully conscious
        self.internal_state = "baseline"

        # Experience counter
        self.experience_count = 0
        self.learning_events = 0

    def _wire_hidden_pool(self, seed: int = 42):
        """Sparse bidirectional synapses: hidden core <-> pool units.

        Deterministic (seeded) wiring in the shared network: each
        hidden neuron drives a sample of pool units and each pool
        unit drives a few hidden neurons, at a weight strong enough
        that a firing presynaptic side measurably moves the other
        side. This is what makes the pool and the spiking recurrent
        core one substrate rather than two neighbouring systems:
        perceive drives hidden -> pool, and pool store/recall/replay
        drives pool -> hidden, through the same Synapse objects.
        """
        rng = random.Random(seed + 777)
        pool_ids = list(self.memory.pool.pool_ids)
        hidden = list(self.hidden_pool)
        if not pool_ids or not hidden:
            return
        per_hidden = min(48, len(pool_ids))
        for h in hidden:
            for pid in rng.sample(pool_ids, per_hidden):
                self.network.add_synapse(h, pid, weight=0.15)
        per_pool = min(3, len(hidden))
        for pid in pool_ids:
            for h in rng.sample(hidden, per_pool):
                self.network.add_synapse(pid, h, weight=0.15)

    # -- encoding helpers -------------------------------------------------

    def _encode_current(self, value) -> float:
        """Sensory transduction: a value becomes drive current (mV-ish).

        Any presented stimulus must be able to make its input neuron
        fire within the 10-step window, whatever its raw magnitude.
        """
        if isinstance(value, bool):
            return 12.0 if value else 5.0
        if isinstance(value, (int, float)):
            sign = -1.0 if value < 0 else 1.0
            return sign * (8.0 + min(8.0, abs(float(value))))
        return 5.0 + 10.0 * stable_encode(value)

    def _ensure_input(self, key: str) -> str:
        """Return the input neuron for ``key``, creating + wiring it."""
        neuron_id = f"input_{key}"
        if neuron_id not in self.network.neurons:
            self.network.add_neuron(neuron_id)
            self.network.connect_input_to_pool(neuron_id, self.hidden_pool,
                                               weight=0.2)
        return neuron_id

    # -- the loop ----------------------------------------------------------

    def perceive(self, input_data: dict, source: str = "external") -> dict:
        """Perceive input: attention -> network -> modulate -> remember."""
        salience = self._compute_salience(input_data)
        relevance = self.thalamus.compute_relevance(
            AttentionSignal(source=source, content=input_data,
                            salience=salience, relevance=0.5,
                            timestamp=time.time())
        )

        attended = self.thalamus.receive_signal(
            source=source,
            content=input_data,
            salience=salience,
            relevance=relevance,
        )
        if not attended:
            return {"status": "inhibited", "reason": "low_priority"}

        result = self._process(input_data)

        emotional_weight = self._compute_emotional_weight(input_data)
        memory = self.memory.experience(input_data, emotional_weight)
        if memory is not None:
            self.learning_events += 1
        self.experience_count += 1
        result["memory_encoded"] = memory is not None
        result["emotional_weight"] = round(emotional_weight, 3)
        return result

    def _process(self, input_data: dict) -> dict:
        """Process attended input through brain mechanisms. No LLM."""
        # 1. Transduce each input into its neuron; run network dynamics.
        # The stimulus is sustained across the 10 steps (a presented
        # stimulus does not vanish after 1 ms), so each input neuron is
        # driven once per step and the queued drive is applied exactly
        # once per step by network.step().
        input_neurons = [(k, self._ensure_input(k), v)
                         for k, v in input_data.items()]
        spikes = []
        for _ in range(10):  # 10 time steps
            for _key, neuron_id, value in input_neurons:
                self.network.stimulate(neuron_id, self._encode_current(value))
            spikes.extend(self.network.step())

        # 2. Timing + emotion + neuromodulation.
        self.oscillations.update(dt=0.01)
        emotional_tags = self._compute_emotions(input_data)
        self._update_neuromodulation(input_data, spikes)

        # 3. Plasticity rate follows the chemistry.
        plasticity_rate = self.neuromodulation.get_plasticity_rate()
        for synapse in self.network.synapses.values():
            # Pool-pool synapses learn by the pool's Hebbian
            # store/consolidate rule (plasticity locked at 0); every
            # other synapse follows the chemistry.
            if (synapse.pre_id.startswith("pool_")
                    and synapse.post_id.startswith("pool_")):
                continue
            synapse.plasticity_rate = plasticity_rate

        return self._generate_response(spikes, emotional_tags)

    # -- salience / emotion / modulation -----------------------------------

    def _compute_salience(self, data: dict) -> float:
        similar_count = 0
        for memory in self.memory.hippocampus.memories.values():
            if self.memory.hippocampus._compute_similarity(memory.content, data) > 0.5:
                similar_count += 1
        novelty = 1.0 / (1.0 + similar_count * 0.3)

        emotional = 0.0
        for value in data.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                emotional += abs(value) * 0.1
        return min(1.0, novelty * 0.6 + emotional * 0.4)

    def _compute_emotional_weight(self, data: dict) -> float:
        weight = 0.5  # baseline; most presented things are worth keeping
        for value in data.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                weight += abs(value) / 100.0
            elif isinstance(value, str):
                weight += 0.1
        return min(1.0, weight)

    def _compute_emotions(self, data: dict) -> list:
        tags = []
        novelty = self._compute_salience(data)
        if novelty > 0.5:
            tags.append(self.emotions.tag_experience(
                EmotionType.NOVELTY, intensity=novelty, valence=0.3))
        for value in data.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if value > 50:
                    tags.append(self.emotions.tag_experience(
                        EmotionType.REWARD, intensity=value / 100.0, valence=0.8))
                elif value < -50:
                    tags.append(self.emotions.tag_experience(
                        EmotionType.PAIN, intensity=abs(value) / 100.0, valence=-0.8))
        return tags

    def _update_neuromodulation(self, data: dict, spikes: list):
        salience = self._compute_salience(data)
        self.neuromodulation.release(Modulator.NOREPINEPHRINE, salience * 0.3)

        reward = sum(v for v in data.values()
                     if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0)
        if reward > 0:
            self.neuromodulation.compute_reward_prediction_error(reward)

        if salience > 0.5:
            self.neuromodulation.release(Modulator.ACETYLCHOLINE, 0.3)

    def _generate_response(self, spikes: list, emotional_tags: list) -> dict:
        """Response is a readout of brain state, not a prediction."""
        return {
            "status": "processed",
            "network_activity": round(self.network.network_activity, 3),
            "dominant_emotion": self.emotions.get_dominant_emotion().name,
            "oscillation_state": self.oscillations.dominant_wave.name,
            "attention_focus": self.thalamus.current_focus,
            "spike_count": len(spikes),
            "neuromodulation": self.neuromodulation.get_state(),
        }

    # -- thinking / memory API (used by the demo task) ----------------------

    def think(self, duration_ms: float = 100.0) -> dict:
        """Think: replay stored episodes through network + pool.

        Not cosmetic. The loop:
        1. For each episodic memory: re-drive its sensory inputs
           through the spiking network (spikes are counted, so the
           returned ``activity`` is measured, not 0.0 by accident).
        2. Replay every stored pool pattern through the unified
           substrate itself: drive its pool neurons in the shared
           network (``pool_replay_spikes``), so think() exercises
           the same neurons/synapses recall uses.
        3. Consolidate hippocampus -> neocortex and replay every
           pool pattern (Hebbian strengthening at half rate).
        4. Report replay counts, pool stats and measured activity.
        """
        all_spikes = []
        # 1. Replay: brief internal dynamics + episode replay.
        steps = int(max(5, duration_ms / 10.0))
        for _ in range(steps):
            all_spikes.extend(self.network.step())
            self.oscillations.update(dt=0.001)
            self.neuromodulation.decay(dt=0.001)
            self.emotions.decay(dt=0.001)

        replayed_memories = 0
        replay_spikes = 0
        for memory in list(self.memory.hippocampus.memories.values()):
            replayed_memories += 1
            # Re-present the stored content: drive each stored field
            # through its input neuron for a few steps.
            inputs = [(k, self._ensure_input(k), v)
                      for k, v in memory.content.items()]
            for _ in range(5):
                for _key, neuron_id, value in inputs:
                    self.network.stimulate(neuron_id, self._encode_current(value))
                replay_spikes += len(self.network.step())

        # 2. Replay through the unified pool substrate: fire every
        # stored pattern's pool neurons in the shared network.
        pool_replay_spikes = 0
        for entry in list(self.memory.pool.entries.values()):
            pool_replay_spikes += self.memory.pool.reactivate(entry.pattern)
        replay_spikes += pool_replay_spikes

        # 3. Consolidate (hippocampus -> neocortex + pool replay).
        consolidation = self.memory.consolidate(force=True) or {}
        pool_stats = consolidation.get("pool", {})

        total_spikes = len(all_spikes) + replay_spikes
        # Activity is the measured network activity after replay. If
        # the replay drove spikes, this is > 0; an empty brain with
        # no spikes honestly reports the (low) activity it has.
        return {
            "spikes": total_spikes,
            "replay_spikes": replay_spikes,
            "pool_replay_spikes": pool_replay_spikes,
            "replayed_memories": replayed_memories,
            "activity": round(self.network.network_activity, 3),
            "oscillations": self.oscillations.dominant_wave.name,
            "emotional_state": self.emotions.get_dominant_emotion().name,
            "consolidated": consolidation.get("hippocampus_consolidated", 0),
            "transferred_to_neocortex": consolidation.get("transferred_to_neocortex", 0),
            "pool": pool_stats,
        }

    def sleep(self, cycles: int = 1) -> dict:
        """Sleep: consolidation cycles with no external input.

        Each cycle runs the same replay + consolidate as think(),
        without perceiving. Returns aggregated pool/hippocampus
        stats so callers (and the pool_recall demo) can verify that
        sleep strengthened something.
        """
        self.awake = False
        stats = {"cycles": cycles, "replayed_memories": 0,
                 "replay_spikes": 0, "pool_replay_spikes": 0, "pool": {}}
        try:
            for _ in range(cycles):
                out = self.think(duration_ms=50.0)
                stats["replayed_memories"] += out.get("replayed_memories", 0)
                stats["replay_spikes"] += out.get("replay_spikes", 0)
                stats["pool_replay_spikes"] += out.get("pool_replay_spikes", 0)
                stats["pool"] = out.get("pool", {})
        finally:
            self.awake = True
        return stats

    def recall_from_partial(self, cue: dict) -> list:
        """Recall from a partial cue (pattern completion).

        E.g. cue ``{"item": "beta"}`` completes to the full
        stored ``{"item": "beta", "position": 1}``.
        """
        return self.memory.recall_from_cue(cue)

    # Alias: same partial-cue completion under the shorter name.
    def recall_from_cue(self, cue: dict) -> list:
        return self.memory.recall_from_cue(cue)

    def recall(self, query: dict, max_results: int = 5) -> list:
        """Recall episodic memories matching ``query``."""
        return self.memory.recall(query)

    def learn_sequence(self, items: list) -> dict:
        """Demo task: perceive a sequence of items, in order.

        Each item is perceived as ``{"item": name, "position": i}`` so
        the brain encodes what happened and where in the sequence.
        Returns the list of perceive() results.
        """
        results = []
        for i, item in enumerate(items):
            results.append(self.perceive({"item": item, "position": i}))
        return {
            "items": items,
            "processed": sum(1 for r in results if r.get("status") == "processed"),
            "encoded": sum(1 for r in results if r.get("memory_encoded")),
        }

    def recall_sequence(self, items: list) -> dict:
        """Check how many sequence items the brain can recall."""
        found = []
        for i, item in enumerate(items):
            query = {"item": item, "position": i}
            hits = self.recall(query)
            if any(h.content == query for h in hits):
                found.append(item)
        return {"expected": items, "recalled": found,
                "recall_count": len(found), "total": len(items)}

    # -- talkable brain (free chat on top of recall) ---------------------
    # Thin delegations to ni.conversation.TalkableBrain wrapping this
    # same brain, cached so RNG / consolidator state persists across
    # turns. See ni/conversation.py for the honest design + limits.

    def _talkable(self):
        adapter = getattr(self, "_talkable_adapter", None)
        if adapter is None:
            from .conversation import TalkableBrain
            adapter = TalkableBrain(brain=self)
            self._talkable_adapter = adapter
        return adapter

    def hear(self, text: str, speaker: str = "user") -> dict:
        """Hear free text (full brain loop + per-word recall links).

        Taught utterances are the eligible fragment sources for
        compose()/predict_next()/generate().
        """
        return self._talkable().hear(text, speaker=speaker)

    def respond(self, text: str, speaker: str = "user") -> dict:
        """One chat turn: recall from memory, talk back freely.

        Replies may be composed, recalled whole, novel-crossed
        or generated stepwise from an attested start (see
        ``TalkableBrain.respond``). Incoming turns are remembered
        (recall/sleep/background/novelty) but flagged out as
        fragment sources; teach lines with hear() for
        compose()/predict_next()/generate().
        """
        return self._talkable().respond(text, speaker=speaker)

    def chat(self, text: str, speaker: str = "user") -> dict:
        """Alias for respond(): talk to the brain, it talks back."""
        return self.respond(text, speaker=speaker)

    def say(self) -> str:
        """Volunteer an utterance from memory ("" if nothing heard)."""
        return self._talkable().say()

    def compose(self, cue_token=None) -> dict:
        """Recompose a novel utterance from hear()-taught fragments.

        Pure with respect to memory storage (validating a candidate
        drives the unified pool through both gates -- bag
        completion, then sequential in-order validation --
        spike/drive counters move as evidence in
        ``result["substrate"]``); see
        ``TalkableBrain.compose`` for the honest operational
        definition and limits.
        """
        return self._talkable().compose(cue_token=cue_token)

    def say_composed(self, cue_token=None) -> str:
        """Speak a newly composed line ("" if nothing composes)."""
        return self._talkable().say_composed(cue_token=cue_token)

    def predict_next(self, prefix=None, max_candidates: int = 4) -> dict:
        """Predict the next token after a hear()-taught prefix, in order.

        Pure with respect to memory storage (sequential validation
        drives the unified pool -- spike/drive counters move as
        evidence in ``result["substrate"]["steps"]``); see
        ``TalkableBrain.predict_next`` for the honest operational
        definition and limits.
        """
        return self._talkable().predict_next(
            prefix=prefix, max_candidates=max_candidates)

    def generate(self, start_token=None, max_tokens: int = 12) -> dict:
        """Generate a whole line token by token from a start token.

        Starts/transitions come from hear()-taught eligible sources
        only; respond() turns are not fragment sources.

        Pure with respect to memory storage (each step's
        ``predict_next`` sequential validation drives the unified
        pool -- spike/drive counters move as evidence in
        ``result["steps"]``); see ``TalkableBrain.generate`` for
        the honest operational definition and limits.
        """
        return self._talkable().generate(
            start_token=start_token, max_tokens=max_tokens)

    def generate_novel(self, start_token=None, max_tokens: int = 12,
                       max_candidates: int = 4,
                       node_budget: int = 10000) -> dict:
        """Generate a novel line crossing between hear()-taught sources.

        generate()/say_composed()/compose()/predict_next()
        defaults unchanged; respond() uses it in its fallback
        after composed/recall fail, before verbatim generation,
        and say() tries it first from its weighted pick's seed.
        Pure with respect to memory storage (sequential
        + bag validation drive the unified pool -- counters move as
        evidence); see ``TalkableBrain.generate_novel``.
        """
        return self._talkable().generate_novel(
            start_token=start_token, max_tokens=max_tokens,
            max_candidates=max_candidates, node_budget=node_budget)

    def say_generated(self, start_token=None,
                      max_tokens: int = 12) -> str:
        """Speak a stepwise-generated line ("" if it refuses)."""
        return self._talkable().say_generated(
            start_token=start_token, max_tokens=max_tokens)

    def say_novel(self, start_token=None,
                  max_tokens: int = 12, max_candidates: int = 4,
                  node_budget: int = 10000) -> str:
        """Speak a stepwise novel crossing ("" if it refuses)."""
        return self._talkable().say_novel(
            start_token=start_token, max_tokens=max_tokens,
            max_candidates=max_candidates, node_budget=node_budget)

    def start_background_consolidation(self) -> dict:
        """Consolidate a memory snapshot in the background.

        The consolidated copy swaps in between turns; chat never
        waits on it and no turn is lost. See ni/memory/versioned.py.
        """
        return self._talkable().start_background_consolidation()

    def get_state(self) -> dict:
        """Get complete brain state."""
        return {
            "name": self.name,
            "age": time.time() - self.born_at,
            "awake": self.awake,
            "consciousness_level": self.consciousness_level,
            "internal_state": self.internal_state,
            "experience_count": self.experience_count,
            "learning_events": self.learning_events,
            "network": self.network.get_stats(),
            "memory": self.memory.get_stats(),
            "emotions": self.emotions.get_emotional_state(),
            "oscillations": self.oscillations.get_state(),
            "attention": self.thalamus.get_state(),
            "neuromodulation": self.neuromodulation.get_state(),
        }

    def __repr__(self):
        return (
            f"NIBrain({self.name}: "
            f"neurons={self.network.neuron_count}, "
            f"synapses={self.network.synapse_count}, "
            f"experiences={self.experience_count})"
        )
