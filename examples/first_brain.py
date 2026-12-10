"""First brain: learn and remember a simple sequence.

Demo task (step 5 of the revival): the brain perceives a short
sequence, thinks (internal dynamics + consolidation), then recalls
each item. Recall is exact-match hippocampal recall; the spiking
network underneath runs STDP throughout, which is reported honestly
as average synaptic weight before/after rather than claimed as
"emergent intelligence".

Run:  python3 examples/first_brain.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ni.brain import NIBrain, stable_encode


def main():
    brain = NIBrain(name="first_brain")
    print(f"brain: {brain}")
    print(f"stable_encode('alpha') = {stable_encode('alpha'):.4f} "
          f"(same every run, unlike hash())")

    sequence = ["alpha", "beta", "gamma", "delta"]
    weight_before = brain.network.average_weight
    print(f"\nlearning sequence: {sequence}")

    for i, item in enumerate(sequence):
        result = brain.perceive({"item": item, "position": i})
        print(f"  perceive {item!r:8} -> {result['status']}, "
              f"spikes={result['spike_count']}, "
              f"memory_encoded={result['memory_encoded']}, "
              f"emotion={result['dominant_emotion']}, "
              f"wave={result['oscillation_state']}")

    thought = brain.think(duration_ms=100.0)
    print(f"\nthinking: {thought}")
    print(f"average synaptic weight: {weight_before:.4f} -> "
          f"{brain.network.average_weight:.4f} (STDP was running)")

    recalled = brain.recall_sequence(sequence)
    print(f"\nrecall: {recalled['recalled']} "
          f"({recalled['recall_count']}/{recalled['total']})")

    missing = brain.recall_sequence(sequence + ["never_seen"])
    print(f"recall with a stranger added: {missing['recalled']} "
          f"(stranger correctly absent: {'never_seen' not in missing['recalled']})")

    assert recalled["recall_count"] == recalled["total"], "sequence recall failed"
    assert "never_seen" not in missing["recalled"], "false recall!"
    print("\nOK: learned the sequence, recalled it exactly, no false memories.")


if __name__ == "__main__":
    main()
