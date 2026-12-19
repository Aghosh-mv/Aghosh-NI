"""
Versioned background consolidation for the talkable brain.

The serving problem: chat must stay responsive and must never lose a
turn, while consolidation (replay + hippocampus -> neocortex transfer
+ pool strengthening, the ``sleep`` step) is real work that mutates
memory state.

Design (the option recommended for the talkable brain):

1. Every experience is appended to ``MemorySystem.experience_log``
   immediately and stored in the live memory, so the current chat
   turn is served from the freshest state.
2. A background consolidator works on a *snapshot*: a deep copy of
   the hippocampus / pool / neocortex / cerebellum / working memory
   taken at a known log length (its ``base_version``). The copy is
   consolidated off to the side; the live memory is untouched, so
   chat keeps serving from the last saved state.
3. The consolidated snapshot is swapped in only *between turns*
   (``poll()``, called at the start of a chat turn), never mid-turn.
4. Experiences logged after the snapshot (the tail) are replayed on
   top of the swapped-in state, so no turn is ever lost in the swap.
   ``memory_versions()`` reports ``logged`` / ``consolidated_up_to``
   / ``pending`` so freshness is observable, not asserted.

Failure semantics: if consolidation raises, the snapshot is dropped,
the live memory keeps serving unchanged, and ``last_error`` records
what happened. A partial snapshot is never applied.

This module is deliberately dependency-light (stdlib ``threading`` +
``copy``) and Python 3.9 compatible.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class MemorySnapshot:
    """A copy of memory state at ``log_len`` experiences.

    Owns its components after creation: consolidating it must not
    affect the live system it was copied from (deep-copy isolation,
    including pool entries' back-references to hippocampus Memory
    objects, which stay pointing at the snapshot's own copies).
    Apply a snapshot at most once; applying transfers ownership.
    """

    log_len: int
    hippocampus: object
    neocortex: object
    cerebellum: object
    working_memory: object
    pool: object
    last_consolidation: float
    consolidation_interval: float
    stats: Optional[dict] = field(default=None)
    error: Optional[str] = field(default=None)

    @property
    def network(self):
        """The snapshot's unified spiking network.

        The pool's network is deep-copied along with the pool in
        ``make_snapshot`` (pool units are neurons there and
        pool weights are its synapses), so consolidating a snapshot
        replays through a private copy of the substrate and never
        touches the live network.
        """
        return self.pool.network


def make_snapshot(memory_system) -> MemorySnapshot:
    """Deep-copy the live memory state at the current log length."""
    # One deepcopy call over the tuple so shared references (pool
    # entries -> hippocampus Memory objects) stay shared *within*
    # the copy instead of becoming disconnected duplicates.
    hippocampus, neocortex, cerebellum, working_memory, pool = copy.deepcopy(
        (
            memory_system.hippocampus,
            memory_system.neocortex,
            memory_system.cerebellum,
            memory_system.working_memory,
            memory_system.pool,
        )
    )
    return MemorySnapshot(
        log_len=len(memory_system.experience_log),
        hippocampus=hippocampus,
        neocortex=neocortex,
        cerebellum=cerebellum,
        working_memory=working_memory,
        pool=pool,
        last_consolidation=memory_system.last_consolidation,
        consolidation_interval=memory_system.consolidation_interval,
    )


def consolidate_snapshot(snapshot: MemorySnapshot) -> dict:
    """Run the normal consolidation loop on a snapshot copy only."""
    from .system import MemorySystem

    shell = MemorySystem.__new__(MemorySystem)
    shell.hippocampus = snapshot.hippocampus
    shell.neocortex = snapshot.neocortex
    shell.cerebellum = snapshot.cerebellum
    shell.working_memory = snapshot.working_memory
    shell.pool = snapshot.pool
    shell.last_consolidation = snapshot.last_consolidation
    shell.consolidation_interval = snapshot.consolidation_interval
    shell.experience_log = []
    shell.consolidated_up_to = snapshot.log_len
    stats = shell.consolidate(force=True) or {}
    snapshot.stats = stats
    return stats


def apply_snapshot(memory_system, snapshot: MemorySnapshot) -> dict:
    """Swap a consolidated snapshot in, replaying the pending tail.

    Experiences logged after the snapshot was taken are re-encoded
    on top of the swapped-in state, in order, so a turn taken while
    consolidation ran is still recallable afterwards.
    """
    if snapshot.error is not None:
        raise ValueError(f"refusing to apply failed snapshot: {snapshot.error}")
    tail = list(memory_system.experience_log[snapshot.log_len:])
    memory_system.hippocampus = snapshot.hippocampus
    memory_system.neocortex = snapshot.neocortex
    memory_system.cerebellum = snapshot.cerebellum
    memory_system.working_memory = snapshot.working_memory
    memory_system.pool = snapshot.pool
    memory_system.last_consolidation = snapshot.last_consolidation
    memory_system.consolidated_up_to = snapshot.log_len
    for content, emotional_weight in tail:
        memory_system._encode_experience(dict(content), emotional_weight)
    return {
        "applied": True,
        "base_version": snapshot.log_len,
        "replayed_tail": len(tail),
        "versions": memory_system.memory_versions(),
        # After the swap the serving memory's pool -- and hence the
        # brain's network, which delegates to it -- is the snapshot's
        # unified substrate (same neurons/synapses the consolidation
        # replayed through), plus the tail re-encoded on top.
        "network_neurons": memory_system.network.neuron_count,
        "network_synapses": memory_system.network.synapse_count,
    }


class BackgroundConsolidator:
    """Consolidate snapshots in a thread; swap in between turns.

    ``consolidate_fn`` is injectable for tests (slow / failing
    consolidations). It receives the snapshot and returns stats;
    the default is :func:`consolidate_snapshot`.
    """

    def __init__(self, memory_system,
                 consolidate_fn: Optional[Callable[[MemorySnapshot], dict]] = None):
        self.memory_system = memory_system
        self._consolidate_fn = consolidate_fn or consolidate_snapshot
        self._thread: Optional[threading.Thread] = None
        self._pending_snapshot: Optional[MemorySnapshot] = None
        self._pending_error: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_stats: Optional[dict] = None
        self.applied_count = 0
        self.request_count = 0

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _finish(self, snapshot: MemorySnapshot, error: Optional[str]) -> None:
        snapshot.error = error
        self._pending_snapshot = snapshot
        self._pending_error = error

    def _run(self, snapshot: MemorySnapshot) -> None:
        try:
            self._consolidate_fn(snapshot)
        except Exception as exc:  # consolidation failure must not kill serving
            self._finish(snapshot, f"{type(exc).__name__}: {exc}")
            return
        self._finish(snapshot, None)

    def request(self) -> bool:
        """Snapshot now and consolidate it in a background thread.

        Returns False (and does nothing) if a consolidation is
        already running; callers simply poll again next turn.
        """
        if self.busy:
            return False
        snapshot = make_snapshot(self.memory_system)
        self._pending_snapshot = None
        self._pending_error = None
        self.request_count += 1
        self._thread = threading.Thread(
            target=self._run, args=(snapshot,), daemon=True,
            name="ni-consolidator",
        )
        self._thread.start()
        return True

    def run_once(self) -> dict:
        """Synchronous snapshot + consolidate (result still needs poll())."""
        if self.busy:
            return {"started": False, "reason": "running"}
        self.request_count += 1
        snapshot = make_snapshot(self.memory_system)
        try:
            self._consolidate_fn(snapshot)
            self._finish(snapshot, None)
        except Exception as exc:
            self._finish(snapshot, f"{type(exc).__name__}: {exc}")
        return {"started": True, "base_version": snapshot.log_len,
                "error": self._pending_error}

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Join the background thread. False if still running."""
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self.busy

    def poll(self) -> dict:
        """Between-turns swap point. Call at the start of a chat turn.

        Applies the finished snapshot (replaying its tail) or, on
        failure / while still running / when idle, leaves the live
        memory exactly as it was and says why.
        """
        if self.busy:
            return {"applied": False, "reason": "running",
                    "versions": self.memory_system.memory_versions()}
        snapshot = self._pending_snapshot
        if snapshot is None:
            return {"applied": False, "reason": "idle",
                    "versions": self.memory_system.memory_versions()}
        error = self._pending_error
        self._pending_snapshot = None
        self._pending_error = None
        self._thread = None
        if error is not None:
            self.last_error = error
            return {"applied": False, "reason": "failed", "error": error,
                    "versions": self.memory_system.memory_versions()}
        result = apply_snapshot(self.memory_system, snapshot)
        self.applied_count += 1
        self.last_stats = snapshot.stats
        result["stats"] = snapshot.stats
        return result

    def status(self) -> dict:
        return {
            "busy": self.busy,
            "applied_count": self.applied_count,
            "request_count": self.request_count,
            "last_error": self.last_error,
            "last_stats": self.last_stats,
            "versions": self.memory_system.memory_versions(),
        }
