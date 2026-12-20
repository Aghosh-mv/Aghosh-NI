"""
Pool-Associative Memory - recurrent pool with sparse distributed codes.

Not a dict lookup. Not embeddings. A recurrent pool of neurons where
a partial cue can reactivate the whole stored pattern (pattern
completion).

Unified substrate (feature/unified-brain): the pool is no longer a
separate abstract weight matrix with its own private encoding path.
Each pool unit is a real spiking ``Neuron`` (``pool_0`` ...
``pool_511``) in a ``NeuralNetwork``, and each recurrent pool weight
is a real ``Synapse`` in that network's synapse store. Learning,
recall and sleep all *drive* those neurons through
``NeuralNetwork.step()``, so pool activity shows up as spikes (and
STDP traces) in the one shared spiking network -- the same network
``NIBrain`` perceives and thinks through. A standalone
``PoolMemory()`` owns such a network; ``NIBrain`` passes its own
network in, so in a brain there is exactly one substrate.

Design (deliberately small and honest):
- Pool of N neurons (default 512). Each content dict is encoded as a
  sparse set of winners: every key=value pair hashes (SHA-256) to
  `winners_per_field` distinct pool units. A 2-field memory therefore
  has ~32 active units (~6% sparsity). A cue that only contains one
  field holds ~50% of the full pattern. (Encoding behaviour is
  unchanged from the abstract pool: same SHA-256, same winners.)
- Hebbian learning: when a pattern is stored, every pair of active
  units strengthens its recurrent synapse in the network (creating
  the synapse at the learn rate on first use). Later, reactivating
  part of the pattern spreads through those synapses to the rest.
- Recall is two-stage: (1) drive the cue units through the spiking
  network and propagate recurrently over the synapse weights for a
  few steps (top-k per step, cue clamped), (2) score the completed
  active set against every stored pattern by overlap. The best match
  wins only above a threshold, otherwise nothing is recalled (no
  false memories for strangers).
- Consolidation replays every stored pattern through the network
  (driving its neurons, then re-strengthening at half rate), and
  prunes near-zero synapses. This is the sleep step: same code path
  the demo's sleep() calls.

This is associative recall for the chatbot use-case: learn once,
cue with part, get the whole back, learn something else and still
get the first back (sparse codes barely interfere).
"""

import hashlib
import random
import time
from dataclasses import dataclass, field

from ..core.network import NeuralNetwork

POOL_PREFIX = "pool_"


def pool_id(index: int) -> str:
    """Neuron id of pool unit ``index`` in the shared network."""
    return f"{POOL_PREFIX}{index}"


_PARSE_POOL_ID_CACHE: dict = {}
_PARSE_POOL_ID_CACHE_LIMIT = 8192


def _parse_pool_id(neuron_id: str):
    """Pool index for ids like ``pool_17``, else None.

    Pure function of its argument, so results are memoised in a
    bounded module cache (cleared wholesale at the limit). The
    cache is benign under the background consolidator thread:
    concurrent readers/writers only ever store the same value a
    direct computation would return, and CPython dict operations
    are atomic under the GIL. Unhashable inputs fall through to
    the direct computation, exactly as before.
    """
    try:
        return _PARSE_POOL_ID_CACHE[neuron_id]
    except KeyError:
        pass
    except TypeError:
        # Unhashable input (e.g. a list): compute directly below
        # without touching the cache.
        if not isinstance(neuron_id, str) or not neuron_id.startswith(POOL_PREFIX):
            return None
        suffix = neuron_id[len(POOL_PREFIX):]
        return int(suffix) if suffix.isdigit() else None
    if not isinstance(neuron_id, str) or not neuron_id.startswith(POOL_PREFIX):
        result = None
    else:
        suffix = neuron_id[len(POOL_PREFIX):]
        result = int(suffix) if suffix.isdigit() else None
    if len(_PARSE_POOL_ID_CACHE) >= _PARSE_POOL_ID_CACHE_LIMIT:
        _PARSE_POOL_ID_CACHE.clear()
    _PARSE_POOL_ID_CACHE[neuron_id] = result
    return result


def _field_winners(field_text: str, pool_size: int, winners: int) -> set:
    """Deterministic sparse winners for one key=value field."""
    digest = hashlib.sha256(field_text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = random.Random(seed)
    return set(rng.sample(range(pool_size), winners))


def encode_content(content: dict, pool_size: int, winners_per_field: int = 16) -> frozenset:
    """Encode a dict as a sparse union of per-field winners.

    Per-field encoding is what makes partial cues work: the winners
    for {"item": "alpha"} are a subset of the winners for
    {"item": "alpha", "position": 0}.
    """
    active = set()
    for key in sorted(content.keys()):
        active |= _field_winners(f"{key}={content[key]!r}", pool_size, winners_per_field)
    return frozenset(active)


@dataclass
class PoolEntry:
    memory_id: str
    content: dict
    pattern: frozenset
    emotional_weight: float = 0.5
    timestamp: float = 0.0
    strength: float = 1.0
    access_count: int = 0
    consolidated: bool = False


class PoolMemory:
    """Recurrent associative pool with pattern completion.

    The pool units are neurons and the recurrent weights are
    synapses in ``self.network`` (one substrate; see module
    docstring). API-friendly state kept for callers:

      - patterns: memory_id -> frozenset of active pool units
      - entries:  memory_id -> PoolEntry (content, ref to caller
        Memory if set)
      - weights:  read-only dict-of-dicts view, weights[j][i] =
        recurrent synapse weight i -> j, built live from the
        network's synapse store (mutating the view does not mutate
        the network; there is no second weight store to drift).
    """

    def __init__(self, pool_size: int = 512, winners_per_field: int = 16,
                 learn_rate: float = 0.02, completion_steps: int = 5,
                 completion_threshold: float = 0.35,
                 propagation_threshold: float = 0.12,
                 min_cue_overlap: float = 0.25,
                 network=None, drive_current: float = 16.0,
                 drive_steps: int = 2):
        if pool_size < 256:
            raise ValueError("pool-associative memory needs >= 256 pool units")
        self.pool_size = pool_size
        self.winners_per_field = winners_per_field
        self.learn_rate = learn_rate
        self.completion_steps = completion_steps
        self.completion_threshold = completion_threshold
        self.propagation_threshold = propagation_threshold
        self.min_cue_overlap = min_cue_overlap
        self.drive_current = drive_current
        self.drive_steps = drive_steps
        self.patterns: dict[str, frozenset] = {}
        self.entries: dict[str, PoolEntry] = {}
        # The one substrate: pool units exist as neurons in this
        # network, and every recurrent pool weight below is a Synapse
        # in network.synapses. Standalone pools own their network;
        # NIBrain passes its shared network in.
        self.network = network if network is not None else NeuralNetwork()
        self.pool_ids: list[str] = []
        for i in range(pool_size):
            nid = pool_id(i)
            if nid not in self.network.neurons:
                self.network.add_neuron(nid)
            self.pool_ids.append(nid)
        self.total_learned = 0
        self.replay_strengthenings = 0
        # Spiking-drive accounting (proof the pool runs on the
        # network, reported in get_stats / think() / sleep()).
        self.drive_calls = 0
        self.drive_spikes_total = 0
        self.last_drive_spiked: frozenset = frozenset()

    # -- the single weight store ---------------------------------------

    def _synapse_id(self, i: int, j: int) -> str:
        return f"{pool_id(i)}->{pool_id(j)}"

    def _get_synapse(self, i: int, j: int):
        return self.network.synapses.get(self._synapse_id(i, j))

    @property
    def weights(self) -> dict:
        """Live dict-of-dicts view of pool-pool synapse weights.

        weights[j][i] is the weight of synapse pool_i -> pool_j in
        the shared network. Built on access from the synapse store;
        there is no separate pool weight matrix any more.
        """
        view: dict[int, dict[int, float]] = {j: {} for j in range(self.pool_size)}
        for syn in self.network.synapses.values():
            i = _parse_pool_id(syn.pre_id)
            j = _parse_pool_id(syn.post_id)
            if i is None or j is None:
                continue
            if i >= self.pool_size or j >= self.pool_size:
                continue
            view[j][i] = syn.weight
        return view

    def pool_synapse_count(self) -> int:
        """Number of pool->pool synapses in the shared network."""
        n = 0
        for syn in self.network.synapses.values():
            if (_parse_pool_id(syn.pre_id) is not None
                    and _parse_pool_id(syn.post_id) is not None):
                n += 1
        return n

    # -- encoding -------------------------------------------------------

    def encode(self, content: dict) -> frozenset:
        return encode_content(content, self.pool_size, self.winners_per_field)

    def sparsity(self, pattern: frozenset) -> float:
        return len(pattern) / self.pool_size

    # -- learning -------------------------------------------------------

    def _hebbian_strengthen(self, pattern: frozenset, rate: float):
        """Strengthen every pair inside pattern (one Hebbian step).

        Pairs strengthen the corresponding Synapse objects in the
        shared network, creating them at ``rate`` on first use, so
        the learned weights *are* the spiking network's synapses.
        Those synapses carry every driven spike (transmit() in
        step()), but their *learning* rule is this Hebbian
        store/consolidate step: plasticity_rate is locked to 0 so
        simultaneous-drive STDP (dt~0 ties resolved by dict order)
        cannot rewrite learned weights during readout/replay.
        (NIBrain._process likewise leaves pool-pool plasticity at 0;
        hidden-core synapses keep full STDP.)
        """
        active = sorted(pattern)
        seen = 0
        synapses_get = self.network.synapses.get
        for i in active:
            pre = pool_id(i)
            pre_prefix = pre + "->"
            for j in active:
                if i == j:
                    continue
                post = pool_id(j)
                syn = synapses_get(pre_prefix + post)
                if syn is None:
                    syn = self.network.add_synapse(pre, post,
                                                   weight=min(1.0, rate))
                else:
                    # Cap so replay cannot explode.
                    syn.weight = min(1.0, syn.weight + rate)
                syn.plasticity_rate = 0.0
                seen += 1
        return seen

    # -- spiking drive (pool <-> network) -------------------------------

    def _drive_units(self, units, steps: int = None, current: float = None):
        """Drive pool units through the spiking network.

        Stimulates each unit per step and advances the shared
        network, so the units spike, their synapses carry current
        to post-neurons (other pool units and, in a brain, the
        hidden core), and STDP traces accrue on the same synapses
        Hebbian learning strengthens. Returns
        (pool_spike_count, set_of_spiked_pool_units).
        """
        steps = self.drive_steps if steps is None else steps
        current = self.drive_current if current is None else current
        unit_set = {u for u in units if 0 <= u < self.pool_size}
        if not unit_set or steps <= 0:
            self.last_drive_spiked = frozenset()
            return 0, set()
        spiked: set = set()
        count = 0
        for _ in range(steps):
            for u in unit_set:
                self.network.stimulate(pool_id(u), current)
            for spike in self.network.step():
                idx = _parse_pool_id(spike.neuron_id)
                if idx is not None:
                    spiked.add(idx)
                    count += 1
        self.drive_calls += 1
        self.drive_spikes_total += count
        self.last_drive_spiked = frozenset(spiked)
        return count, spiked

    def reactivate(self, pattern, steps: int = None) -> int:
        """Replay one stored pattern through the unified substrate.

        Drives the pattern's neurons in the shared network (think /
        sleep replay). Returns the number of pool spikes produced.
        """
        count, _spiked = self._drive_units(set(pattern), steps=steps)
        return count

    def drive_and_complete(self, cue_units) -> dict:
        """Drive cue units through the shared network, then complete.

        Substrate half of composition validation (and any other
        caller that wants measured pool activity for a cue set):
        the cue units spike in ``self.network`` via
        ``_drive_units`` (``network.step()`` -- the same neurons and
        synapses learning/recall/sleep use), then recurrent pool
        synapses propagate the clamped cue via ``_propagate``.
        Returns measured drive evidence plus the completed unit
        set. Stores nothing: patterns/entries are unchanged, while
        drive counters and neuron spike counts move as the
        measurement. Spike counts are live dynamics (they can vary
        between repeated calls); the completed set is deterministic
        given the pool weights, whose plasticity is locked during
        readout.
        """
        units = {u for u in cue_units if 0 <= u < self.pool_size}
        spikes, spiked = self._drive_units(units)
        completed = self._propagate(set(units)) if units else set()
        return {
            "drive_spikes": spikes,
            "spiked_units": len(spiked),
            "cue_units": len(units),
            "completed_units": len(completed),
            "completed": frozenset(completed),
        }

    def store(self, memory_id: str, content: dict, emotional_weight: float = 0.5,
              memory_ref=None):
        """Learn a content dict: encode sparsely, Hebbian-strengthen
        the network synapses, then drive the pattern through the
        spiking network so learning is activity, not just storage."""
        pattern = self.encode(content)
        if not pattern:
            return None
        self.patterns[memory_id] = pattern
        entry = PoolEntry(
            memory_id=memory_id,
            content=dict(content),
            pattern=pattern,
            emotional_weight=emotional_weight,
            timestamp=time.time(),
            strength=max(0.3, min(1.0, emotional_weight + 0.2)),
        )
        # Keep a back-ref to the hippocampus Memory so callers get the
        # same object type they already expect (API compatibility).
        entry.memory_ref = memory_ref  # type: ignore[attr-defined]
        self.entries[memory_id] = entry
        self._hebbian_strengthen(pattern, self.learn_rate)
        # Drive the just-learned pattern through the shared spiking
        # network: pool neurons fire, postsynaptic neurons (pool and
        # hidden core alike) receive current, STDP runs.
        self._drive_units(pattern)
        self.total_learned += 1
        return entry

    def forget(self, memory_id: str):
        self.patterns.pop(memory_id, None)
        self.entries.pop(memory_id, None)

    # -- recall / completion --------------------------------------------

    def _propagate(self, active: set, steps: int = None) -> set:
        """Run recurrent dynamics over synapse weights: top-k per
        step, cue set clamped.

        Each step scores every pool unit by sum of *synapse weights
        in the shared network* from the currently active units,
        then keeps the top-k (k = pattern size for a typical
        memory) plus the cue. This is the spreading that lets a
        partial cue pull the remaining pattern back.
        """
        steps = steps if steps is not None else self.completion_steps
        cue = set(active)
        if not cue:
            return set()
        # Typical pattern width drives k.
        k = max(len(cue), self.winners_per_field * 2)
        k = min(k, self.pool_size)
        current = set(cue)
        network = self.network
        neurons_get = network.neurons.get
        synapses_get = network.synapses.get
        for _ in range(steps):
            scores: dict[int, float] = {}
            for i in current:
                pre_id = pool_id(i)
                neuron = neurons_get(pre_id)
                if neuron is None:
                    continue
                pre_prefix = pre_id + "->"
                for post_id, _w_at_creation in neuron.outgoing:
                    j = _parse_pool_id(post_id)
                    if j is None or j >= self.pool_size:
                        continue
                    syn = synapses_get(pre_prefix + post_id)
                    if syn is None:
                        continue
                    scores[j] = scores.get(j, 0.0) + syn.weight
            # Require several cue units of evidence: a stored unit
            # needs >= threshold total weight from the active set.
            # One coincidental winner (score ~0.02) cannot spread.
            scores = {j: s for j, s in scores.items()
                      if s >= self.propagation_threshold}
            if not scores:
                break
            top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
            nxt = {j for j, _ in top} | cue
            if nxt == current:
                break
            current = nxt
        return current

    def complete(self, cue_content: dict) -> tuple:
        """Pattern completion from a (possibly partial) content cue.

        Returns (best_entry_or_None, overlap_score, completed_set).
        overlap_score is |completed ∩ pattern| / |pattern| for the best.

        The cue is first driven through the spiking network (its
        units fire in the shared substrate and downstream neurons
        receive their spikes); propagation then runs over the same
        synapses, seeded by the cue set itself (clamped), exactly as
        the abstract pool seeded it. The driven spike set is recorded
        (``last_drive_spiked``) but deliberately not used as the
        propagation seed: driven activity includes downstream
        recruitment beyond the cue, and seeding from it would let
        sheer activity -- not cue overlap -- complete a pattern.
        Guards are unchanged: a stranger cue shares too little of
        any stored pattern and still returns None -- driven spikes
        alone never create a recall.
        """
        if not self.patterns:
            return None, 0.0, set()
        cue_pattern = self.encode(cue_content)
        if not cue_pattern:
            return None, 0.0, set()
        self._drive_units(cue_pattern)
        completed = self._propagate(set(cue_pattern))
        # Direct overlap of the raw cue also counts (recall should not
        # need propagation if the cue was already full).
        candidates = [completed, set(cue_pattern)]
        best_entry = None
        best_score = 0.0
        best_completed = completed
        cue_set = set(cue_pattern)
        for cand_active in candidates:
            for mid, pat in self.patterns.items():
                if not pat:
                    continue
                # Stranger guard: the raw cue must share a real
                # fraction of the pattern; propagation alone from
                # 1-2 coincidental winners is not a recall.
                if len(cue_set & set(pat)) / len(pat) < self.min_cue_overlap:
                    continue
                overlap = len(cand_active & set(pat)) / len(pat)
                # Mild boost for emotional weight (amygdala tag).
                entry = self.entries[mid]
                boosted = overlap + 0.02 * entry.emotional_weight
                if boosted > best_score:
                    best_score = boosted
                    best_entry = entry
                    best_completed = cand_active
        if best_entry is None:
            return None, 0.0, set()
        # best_score includes tiny emotion boost; report raw overlap.
        raw = len(best_completed & set(best_entry.pattern)) / len(best_entry.pattern) if best_entry.pattern else 0.0
        if raw < self.completion_threshold:
            return None, raw, best_completed
        return best_entry, raw, best_completed

    def recall(self, query: dict, max_results: int = 5):
        """Recall entries matching query (pool-first path).

        Returns a list of entries (PoolEntry) with a .content dict,
        sorted best-first. Callers that need hippocampus Memory objects
        should map via entry.memory_ref (MemorySystem does this).
        """
        best, score, _completed = self.complete(query)
        if best is None:
            return []
        best.access_count += 1
        best.strength = min(1.0, best.strength + 0.05)
        return [best]

    # -- consolidation / sleep ------------------------------------------

    def _remove_synapse(self, synapse_id: str):
        """Remove one synapse from the network store and adjacency."""
        syn = self.network.synapses.pop(synapse_id, None)
        if syn is None:
            return False
        pre = self.network.neurons.get(syn.pre_id)
        if pre is not None:
            pre.outgoing = [(p, w) for (p, w) in pre.outgoing
                            if p != syn.post_id]
        post = self.network.neurons.get(syn.post_id)
        if post is not None:
            post.incoming = [(p, w) for (p, w) in post.incoming
                             if p != syn.pre_id]
        return True

    def consolidate(self) -> dict:
        """Sleep step: replay every pattern through the unified pool.

        Each pattern is (a) completed from a 50% subsample over the
        synapse weights, (b) re-strengthened at half rate in the
        network synapse store, and (c) driven through the spiking
        network (its neurons fire; ``drive_spikes`` counts them).
        Near-zero synapses are pruned from the network. Returns
        stats so think()/sleep() can report non-cosmetic work.
        """
        replayed = 0
        strengthenings = 0
        drive_spikes = 0
        for mid, pat in list(self.patterns.items()):
            # Replay: start from a 50% subsample (deterministic) and
            # let the pool complete it, then Hebbian-strengthen the
            # completed set. This is the hippocampal replay loop in
            # miniature.
            ordered = sorted(pat)
            half = set(ordered[::2]) if len(ordered) > 2 else set(ordered)
            completed = self._propagate(half, steps=3)
            # Strengthen the full original pattern (what was learned),
            # at half rate so encoding stays dominant.
            dp = self._hebbian_strengthen(pat, self.learn_rate * 0.5)
            strengthenings += dp
            # Replay through the substrate: fire the pattern's
            # neurons in the shared spiking network.
            spikes, _spiked = self._drive_units(pat, steps=2)
            drive_spikes += spikes
            replayed += 1
            entry = self.entries.get(mid)
            if entry is not None:
                entry.consolidated = True
                entry.strength = min(1.0, entry.strength + 0.1)
        # Prune exact zeros / tiny pool synapses from the network.
        pruned = 0
        dead_ids = [
            sid for sid, syn in list(self.network.synapses.items())
            if syn.weight < 1e-6
            and _parse_pool_id(syn.pre_id) is not None
            and _parse_pool_id(syn.post_id) is not None
        ]
        for sid in dead_ids:
            if self._remove_synapse(sid):
                pruned += 1
        self.replay_strengthenings += strengthenings
        return {
            "replayed": replayed,
            "strengthenings": strengthenings,
            "pruned_weights": pruned,
            "drive_spikes": drive_spikes,
            "pool_size": self.pool_size,
        }

    def get_stats(self) -> dict:
        return {
            "pool_size": self.pool_size,
            "patterns_stored": len(self.patterns),
            "recurrent_weights": self.pool_synapse_count(),
            "total_learned": self.total_learned,
            "replay_strengthenings": self.replay_strengthenings,
            "winners_per_field": self.winners_per_field,
            "drive_spikes": self.drive_spikes_total,
            "drive_calls": self.drive_calls,
            "substrate": "unified_spiking_pool",
        }
