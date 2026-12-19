"""Unified-brain demo: one substrate for pool recall + spiking network.

Run:  python3 examples/unified_brain.py

Before unification, Aghosh-NI had two separate systems side by side:
a 512-unit associative pool (abstract weight matrix) and a 32-neuron
spiking network. Now the pool units ARE neurons in the brain's one
spiking network, and every pool weight is a synapse there. Learning a
sentence fires those neurons; cueing with one word fires them again
and completes the pattern; think/sleep replays patterns as spikes
through the same substrate. This demo shows, in one run:

  1. The substrate: hidden core + pool neurons sharing one network.
  2. An empty brain says nothing.
  3. Talk/learn a sentence; one-word cue recalls the whole sentence
     (pattern completion on the unified substrate).
  4. think()/sleep() replay patterns as spikes, recall still works.
  5. A stranger word gets no fake recall -- it stays silent at the
     memory level (the talkable layer may volunteer real memory,
     but never invents a recall).

Honest boundary (unchanged here): the recall / say() paths reply
with whole remembered utterances, and there is still no novel
grammar generation in the unified substrate itself. The talkable
layer now also has a fragment-recombination path
(``compose`` / ``say_composed``) -- a deterministic search over
stored tokens whose bounded candidates are then driven through
and validated by this substrate's pool completion; see
examples/composed_brain.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ni.conversation import TalkableBrain


def pool_spikes(network):
    return sum(n.spike_count for nid, n in network.neurons.items()
               if nid.startswith("pool_"))


def main():
    tb = TalkableBrain(seed=42)
    brain = tb.brain

    print("1) ONE SUBSTRATE: hidden core + pool neurons, one network")
    print(f"   brain.network is memory.pool.network: "
          f"{brain.network is brain.memory.pool.network}")
    print(f"   neurons={brain.network.neuron_count} "
          f"(hidden core {len(brain.hidden_pool)} + pool "
          f"{brain.memory.pool.pool_size}), "
          f"synapses={brain.network.synapse_count}")
    print(f"   pool stats before learning: {brain.memory.pool.get_stats()}")

    print("\n2) EMPTY BRAIN: say() is silence, not confabulation")
    empty = tb.say()
    print(f"   say() -> {empty!r}")
    assert empty == ""

    print("\n3) TALK/LEARN a sentence, then cue it with one word")
    tb.hear("the telescope shows rings")
    tb.hear("i like rainroot games")
    print(f"   pool spikes so far (learning drove the network): "
          f"{pool_spikes(brain.network)}, "
          f"pool stats: {brain.memory.pool.get_stats()}")
    r1 = tb.respond("telescope?")
    print(f"   you: 'telescope?' -> mode={r1['mode']} "
          f"text={r1['text']!r} cue={r1['cue_token']!r}")
    assert r1["mode"] == "recall" and r1["text"] == "the telescope shows rings"

    print("\n4) SLEEP: replay through the unified substrate, recall again")
    slept = brain.sleep(cycles=1)
    print(f"   sleep: replayed_memories={slept['replayed_memories']} "
          f"pool_replay_spikes={slept['pool_replay_spikes']} "
          f"pool={slept['pool']}")
    assert slept["pool_replay_spikes"] > 0
    r2 = tb.respond("rainroot?")
    print(f"   you: 'rainroot?' -> mode={r2['mode']} text={r2['text']!r}")
    assert r2["mode"] == "recall" and r2["text"] == "i like rainroot games"

    print("\n5) STRANGER: no fake recall (memory stays silent)")
    stranger_hits = brain.recall_from_partial({"token": "qxzvblorp"})
    print(f"   recall_from_partial(stranger) -> {stranger_hits}")
    assert stranger_hits == []
    r3 = tb.respond("qxzvblorp")
    print(f"   you: 'qxzvblorp' -> mode={r3['mode']} text={r3['text']!r} "
          f"cue={r3['cue_token']!r}")
    assert r3["mode"] != "recall" and r3["cue_token"] is None

    print(f"\nfinal pool stats: {brain.memory.pool.get_stats()}")
    print(f"final network: {brain.network.get_stats()}")
    print("OK: one unified substrate -- pool units are spiking neurons, "
          "pool weights are network synapses, learn/cue/think/sleep all "
          "run through it, completion and stranger rejection hold.")


if __name__ == "__main__":
    main()
