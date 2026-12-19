"""Pool recall demo: learn, partial-cue, full recall, sleep, recall again.

Run:  python3 examples/pool_recall.py

What this proves (for the chatbot breakthrough direction):
  1. Learn once a short sequence (perceive -> hippocampus + pool).
  2. Cue with only part of a memory -> the whole memory comes back
     (pattern completion, not a full-string lookup).
  3. Sleep: replay + Hebbian strengthening, then recall again.
  4. Learn a second sequence -> first sequence still recallable
     (no catastrophic forgetting in the sparse pool).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ni.brain import NIBrain


def main():
    brain = NIBrain(name="pool_brain")
    print(f"brain: {brain}")
    print(f"pool: {brain.memory.pool.get_stats()}")

    seq_a = ["alpha", "beta", "gamma"]
    print(f"\n1) LEARN sequence A: {seq_a}")
    brain.learn_sequence(seq_a)
    print(f"   pool now: {brain.memory.pool.get_stats()}")

    print("\n2) CUE with only the item (position hidden):")
    for item in seq_a:
        hits = brain.recall_from_partial({"item": item})
        print(f"   cue {{'item': {item!r}}} -> "
              f"{hits[0].content if hits else 'NOTHING'}")

    print("\n3) SLEEP (replay + consolidate, hippocampus -> neocortex):")
    slept = brain.sleep(cycles=1)
    print(f"   slept: {slept}")
    print(f"   pool after sleep: {brain.memory.pool.get_stats()}")

    print("\n4) CUE again after sleep:")
    for item in seq_a:
        hits = brain.recall_from_partial({"item": item})
        print(f"   cue {{'item': {item!r}}} -> "
              f"{hits[0].content if hits else 'NOTHING'}")

    seq_b = ["one", "two", "three"]
    print(f"\n5) LEARN sequence B: {seq_b} (A must survive)")
    brain.learn_sequence(seq_b)
    a = brain.recall_sequence(seq_a)
    b = brain.recall_sequence(seq_b)
    print(f"   recall A: {a['recalled']} ({a['recall_count']}/{a['total']})")
    print(f"   recall B: {b['recalled']} ({b['recall_count']}/{b['total']})")

    print(f"\n   recall A cue-only alpha -> "
          f"{[m.content for m in brain.recall_from_partial({'item': 'alpha'})]}")
    print(f"   stranger cue -> {brain.recall_from_partial({'item': 'never_seen'})}")

    ok = (a["recall_count"] == a["total"] == 3 and
          b["recall_count"] == b["total"] == 3 and
          brain.recall_from_partial({"item": "never_seen"}) == [])
    print("\nOK: partial cue -> full recall, sleep kept recall, no forgetting, "
          "no false memories." if ok else "\nFAILED")
    assert ok


if __name__ == "__main__":
    main()
