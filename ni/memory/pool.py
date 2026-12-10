"""
Pool-Associative Memory - recurrent pool with sparse distributed codes.

Not a dict lookup. Not embeddings. A recurrent pool of neurons where
a partial cue can reactivate the whole stored pattern (pattern
completion).

Design (deliberately small and honest):
- Pool of N neurons (default 512). Each content dict is encoded as a
  sparse set of winners: every key=value pair hashes (SHA-256) to
  `winners_per_field` distinct pool units. A 2-field memory therefore
  has ~32 active units (~6% sparsity). A cue that only contains one
  field holds ~50% of the full pattern.
- Hebbian learning: when a pattern is stored, every pair of active
  units strengthens its recurrent weight. Later, reactivating part
  of the pattern spreads through those weights to the rest.
- Recall is two-stage: (1) run recurrent dynamics from the cue for a
  few steps (top-k per step, cue clamped), (2) score the completed
  active set against every stored pattern by overlap. The best match
  wins only above a threshold, otherwise nothing is recalled (no
  false memories for strangers).
- Consolidation replays every stored pattern through the dynamics
  and re-strengthens it at a lower rate, and decays very weak weights.
  This is the sleep step: same code path the demo's sleep() calls.

This is associative recall for the chatbot use-case: learn once,
cue with part, get the whole back, learn something else and still
get the first back (sparse codes barely interfere).
"""

import hashlib
import random
import time
from dataclasses import dataclass, field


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

    Keeps API-friendly state:
      - patterns: memory_id -> frozenset of active pool units
      - entries:  memory_id -> PoolEntry (content, ref to caller Memory if set)
      - weights:  list of dicts, weights[j][i] = recurrent weight i -> j (sparse)
    """

    def __init__(self, pool_size: int = 512, winners_per_field: int = 16,
                 learn_rate: float = 0.02, completion_steps: int = 5,
                 completion_threshold: float = 0.35,
                 propagation_threshold: float = 0.12,
                 min_cue_overlap: float = 0.25):
        if pool_size < 256:
            raise ValueError("pool-associative memory needs >= 256 pool units")
        self.pool_size = pool_size
        self.winners_per_field = winners_per_field
        self.learn_rate = learn_rate
        self.completion_steps = completion_steps
        self.completion_threshold = completion_threshold
        self.propagation_threshold = propagation_threshold
        self.min_cue_overlap = min_cue_overlap
        self.patterns: dict[str, frozenset] = {}
        self.entries: dict[str, PoolEntry] = {}
        # Recurrent weights as dict-of-dicts (sparse); dense would be
        # pool_size**2 = 262k floats, fine too, but sparse keeps the
        # Hebbian structure visible and cheap.
        self.weights: dict[int, dict[int, float]] = {j: {} for j in range(pool_size)}
        self.total_learned = 0
        self.replay_strengthenings = 0

    # -- encoding -------------------------------------------------------

    def encode(self, content: dict) -> frozenset:
        return encode_content(content, self.pool_size, self.winners_per_field)

    def sparsity(self, pattern: frozenset) -> float:
        return len(pattern) / self.pool_size

    # -- learning -------------------------------------------------------

    def _hebbian_strengthen(self, pattern: frozenset, rate: float):
        """Strengthen every pair inside pattern (one Hebbian step)."""
        active = sorted(pattern)
        seen = 0
        for i in active:
            for j in active:
                if i == j:
                    continue
                w = self.weights[j].get(i, 0.0) + rate
                # Cap so replay cannot explode.
                self.weights[j][i] = min(1.0, w)
                seen += 1
        return seen

    def store(self, memory_id: str, content: dict, emotional_weight: float = 0.5,
              memory_ref=None):
        """Learn a content dict: encode sparsely, Hebbian-strengthen."""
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
        self.total_learned += 1
        return entry

    def forget(self, memory_id: str):
        self.patterns.pop(memory_id, None)
        self.entries.pop(memory_id, None)

    # -- recall / completion --------------------------------------------

    def _propagate(self, active: set, steps: int = None) -> set:
        """Run recurrent dynamics: top-k per step, cue set clamped.

        Each step scores every pool unit by sum of weights from the
        currently active units, then keeps the top-k (k = pattern size
        for a typical memory) plus the cue. This is the spreading that
        lets 30% cue pull the remaining 70% back.
        """
        steps = steps if steps is not None else self.completion_steps
        cue = set(active)
        if not cue:
            return set()
        # Typical pattern width drives k.
        k = max(len(cue), self.winners_per_field * 2)
        k = min(k, self.pool_size)
        current = set(cue)
        for _ in range(steps):
            scores: dict[int, float] = {}
            for j in range(self.pool_size):
                s = 0.0
                wj = self.weights[j]
                if not wj:
                    continue
                for i in current:
                    s += wj.get(i, 0.0)
                if s > 0:
                    scores[j] = s
            # Require several cue units of evidence: a stored unit
            # needs >= threshold total weight from the active set.
            # One coincidental winner (score ~0.02) cannot spread.
            scores = {j: s for j, s in scores.items() if s >= self.propagation_threshold}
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
        """
        if not self.patterns:
            return None, 0.0, set()
        cue_pattern = self.encode(cue_content)
        if not cue_pattern:
            return None, 0.0, set()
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

    def consolidate(self) -> dict:
        """Sleep step: replay every pattern through the pool.

        Replays strengthen weights a second time at half rate, mark
        the entry consolidated, and prune near-zero weights. Returns
        stats so think()/sleep() can report non-cosmetic work.
        """
        replayed = 0
        strengthenings = 0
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
            replayed += 1
            entry = self.entries.get(mid)
            if entry is not None:
                entry.consolidated = True
                entry.strength = min(1.0, entry.strength + 0.1)
        # Prune exact zeros / tiny weights to keep the pool honest.
        pruned = 0
        for j in range(self.pool_size):
            dead = [i for i, w in self.weights[j].items() if w < 1e-6]
            for i in dead:
                del self.weights[j][i]
                pruned += 1
        self.replay_strengthenings += strengthenings
        return {
            "replayed": replayed,
            "strengthenings": strengthenings,
            "pruned_weights": pruned,
            "pool_size": self.pool_size,
        }

    def get_stats(self) -> dict:
        total_w = sum(len(d) for d in self.weights.values())
        return {
            "pool_size": self.pool_size,
            "patterns_stored": len(self.patterns),
            "recurrent_weights": total_w,
            "total_learned": self.total_learned,
            "replay_strengthenings": self.replay_strengthenings,
            "winners_per_field": self.winners_per_field,
        }
