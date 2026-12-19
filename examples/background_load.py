"""Bounded benchmark: background consolidation cost as memory grows.

For each size this encodes that many synthetic experiences into a
MemorySystem, snapshots it (the unified-network deepcopy a
background consolidation starts from), consolidates the snapshot,
then logs 5 tail experiences on the live memory and swaps the
snapshot in (tail replay included). It prints the measured times,
the unified synapse count, and whether first/mid/last/tail memories
are still recallable and a stranger cues nothing.

Recorded on the 1-CPU development machine during the load probe
behind this example (wall clock varies by machine; treat these as
order-of-magnitude, not promises):

    patterns   snapshot   consolidate   swap(5 tail)   synapses
    10         0.7s       3.0-3.3s      2.0-2.3s       24,700
    25         1.9s       24.6s         7.3s           48,612
    50         5.3s       121.8s        16.2s          80,726

Correctness held at every probed size (recall, tail replay, version
reconciliation, stranger rejection). The cost grows faster than the
pattern count because every pattern drives the one shared unified
network and synapse count grows with patterns. The sentence above
is the finding; run this file to see your own machine's numbers:

    python examples/background_load.py
"""

import sys
import time

sys.path.insert(0, ".")

from ni.memory.system import MemorySystem
from ni.memory.versioned import apply_snapshot, consolidate_snapshot, make_snapshot


def measure(n):
    ms = MemorySystem()
    t0 = time.perf_counter()
    for i in range(n):
        ms.experience(
            {"item": f"item{i}", "position": i, "group": f"g{i % 10}"},
            emotional_weight=0.9,
        )
    encode_s = time.perf_counter() - t0
    synapses = ms.network.synapse_count

    t0 = time.perf_counter()
    snap = make_snapshot(ms)
    snap_s = time.perf_counter() - t0

    for j in range(5):
        ms.experience({"item": f"tail{j}", "position": 1000 + j},
                      emotional_weight=0.9)

    t0 = time.perf_counter()
    stats = consolidate_snapshot(snap)
    consolidate_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    applied = apply_snapshot(ms, snap)
    apply_s = time.perf_counter() - t0

    def recalled(item):
        return any(
            m.content.get("item") == item
            for m in ms.recall_from_cue({"item": item})
        )

    checks = {
        label: recalled(item)
        for label, item in [
            ("first", "item0"),
            ("mid", f"item{n // 2}"),
            ("last", f"item{n - 1}"),
            ("tail0", "tail0"),
            ("tail4", "tail4"),
        ]
    }
    stranger = len(ms.recall_from_cue({"item": "zzzznotpresent"}))
    print(
        f"n={n} encode={encode_s:.2f}s synapses={synapses} "
        f"snapshot={snap_s:.2f}s consolidate={consolidate_s:.2f}s "
        f"(replayed={stats['pool']['replayed']}) "
        f"swap={apply_s:.2f}s tail_replayed={applied['replayed_tail']} "
        f"recall={checks} stranger_hits={stranger} "
        f"versions={ms.memory_versions()}"
    )


if __name__ == "__main__":
    for size in (10, 20):
        measure(size)
    print("DONE")
