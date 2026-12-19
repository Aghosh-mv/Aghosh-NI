"""Composed brain demo: novel sentences recombined from learned fragments.

Run:  python3 examples/composed_brain.py

Before this, the talkable brain could only answer with whole
remembered utterances. Now it can also *recombine* fragments of
lines it heard into a sentence it was never told verbatim:
teach it "the telescope shows rings" and "the compass shows
north", and it can say "the telescope shows north".

What this shows:

  1. An empty brain composes nothing and says nothing.
  2. Teach it two lines sharing bridge tokens ("the", "shows").
  3. ``compose()`` finds a novel recomposition (pure with respect
     to memory storage: stores nothing), with provenance -- which
     heard lines attest it. Each bounded candidate is driven
     through the unified pool (the brain's one spiking network)
     and must pass BOTH gates in order: bag pool completion,
     then sequential in-order validation (every step at
     threshold); the first candidate passing both wins and the
     substrate evidence (spikes, completed units, per-token
     overlaps, per-candidate verdicts) is in the result. A cue
     token ("telescope" / "compass") is honoured.
  4. Sleep consolidation changes nothing: the same novel line
     composes afterwards, and one-word whole recall still works.
  5. ``say_composed()`` speaks a novel line and stores it as the
     brain's own speech; that line is then never re-offered as
     novel for the same cue.
  6. ``respond("telescope compass")`` -- two known tokens cuing
     two different heard lines -- replies with a novel composed
     line (mode="composed", provenance in result["composed"]).
  7. A single-word cue still recalls the whole utterance, and a
     stranger word never fakes a recall or a composition.

Honest boundary: fragment recombination over attested local
transitions, not grammar or semantics. Disjoint lines with no
shared bridge token cannot recompose. The search is a
deterministic graph search over stored tokens, and the pool
substrate validates bounded candidates by driving/completing
their token patterns -- it does not supply word order, grammar
or semantics. See ni/conversation.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMPASS = "the compass shows north"
TEL_NORTH = "the telescope shows north"
COMPASS_RINGS = "the compass shows rings"
TAUGHT = {TEL, COMPASS}


def show(label, result):
    print(f"{label} -> mode={result['mode']} text={result['text']!r} "
          f"cue={result['cue_token']!r}")
    if result.get("composed"):
        c = result["composed"]
        print(f"   composed from {c['sources']!r} cues={c['cue_tokens']!r}")
        sub = c.get("substrate") or {}
        seq = sub.get("sequential") or {}
        print(f"   substrate: validated={sub.get('validated')} "
              f"bag_validated={sub.get('bag_validated')} "
              f"sequential_validated={seq.get('validated')} "
              f"drive_spikes={sub.get('drive_spikes')} "
              f"total_drive_spikes={sub.get('total_drive_spikes')} "
              f"candidates_tried={sub.get('candidates_tried')} "
              f"completed_units={sub.get('completed_units')} "
              f"token_overlaps={sub.get('token_overlaps')!r}")


def main():
    tb = TalkableBrain(seed=42)
    print(f"brain: {tb.brain}")

    print("\n1) EMPTY BRAIN: nothing heard, nothing to recombine")
    print(f"   compose()  -> {tb.compose()}")
    print(f"   say_composed() -> {tb.say_composed()!r}")
    print(f"   say() -> {tb.say()!r}")
    assert tb.compose()["text"] == ""

    print("\n2) TEACH two lines with shared bridge tokens")
    tb.hear(TEL)
    tb.hear(COMPASS)
    print(f"   heard: {TEL!r}")
    print(f"   heard: {COMPASS!r}")

    print("\n3) COMPOSE: novel lines, never told verbatim (compose stores nothing)")
    def pool_neuron_spikes():
        return sum(n.spike_count for nid, n in tb.brain.network.neurons.items()
                   if nid.startswith("pool_"))
    pool_spikes_before = pool_neuron_spikes()
    drives_before = tb.memory.pool.drive_spikes_total
    c = tb.compose()
    sub = c["substrate"]
    print(f"   compose() -> {c['text']!r} sources={c['sources']!r} "
          f"novel={c['novel']}")
    print(f"   substrate: validated={sub['validated']} "
          f"drive_spikes={sub['drive_spikes']} "
          f"spiked_units={sub['spiked_units']} "
          f"completed_units={sub['completed_units']} "
          f"token_overlaps={sub['token_overlaps']!r} "
          f"candidates_tried={sub['candidates_tried']}")
    print(f"   pool neuron spikes {pool_spikes_before} -> "
          f"{pool_neuron_spikes()} (compose drove the unified pool)")
    seq = sub["sequential"]
    print(f"   sequential: validated={seq['validated']} "
          f"drive_spikes={seq['drive_spikes']} "
          f"steps={[(s['token'], s['overlap']) for s in seq['steps']]!r}")
    assert c["text"] == TEL_NORTH and c["novel"]
    assert sub["validated"] and sub["drive_spikes"] > 0
    assert seq["validated"] and seq["drive_spikes"] > 0
    assert sub["bag_validated"] and sub["validated"]
    assert sub["total_drive_spikes"] == (sub["drive_spikes"]
                                         + seq["drive_spikes"])
    assert (tb.memory.pool.drive_spikes_total - drives_before
            == sub["total_drive_spikes"])
    assert [len(r["tokens"]) for r in sub["candidate_evidence"]] == [4]
    assert [s["token"] for s in seq["steps"]] == c["tokens"]
    assert tb.memory.pool.drive_spikes_total > drives_before
    assert pool_neuron_spikes() > pool_spikes_before
    assert c["text"] not in TAUGHT
    assert c["sources"] == [TEL, COMPASS]
    ct = tb.compose("telescope")
    cc = tb.compose("compass")
    print(f"   compose('telescope') -> {ct['text']!r}")
    print(f"   compose('compass')   -> {cc['text']!r}")
    assert "telescope" in ct["tokens"] and ct["text"] not in TAUGHT
    assert "compass" in cc["tokens"] and cc["text"] not in TAUGHT

    print("\n4) SLEEP: composition and whole recall survive consolidation")
    before = tb.compose("compass")["text"]
    slept = tb.brain.sleep(cycles=1)
    print(f"   sleep -> replayed_memories={slept['replayed_memories']} "
          f"pool_replay_spikes={slept['pool_replay_spikes']}")
    after = tb.compose("compass")["text"]
    print(f"   compose('compass') before={before!r} after={after!r}")
    assert after == before == COMPASS_RINGS
    assert tb.compose("compass")["substrate"]["validated"]
    r1 = tb.respond("telescope?")
    show("   you: 'telescope?'", r1)
    assert r1["mode"] == "recall" and r1["text"] == TEL

    print("\n5) SAY_COMPOSED: speak a novel line, store it as own speech")
    said = tb.say_composed("telescope")
    print(f"   say_composed('telescope') -> {said!r}")
    assert said == TEL_NORTH and said not in TAUGHT
    again = tb.compose("telescope")
    print(f"   compose('telescope') afterwards -> {again['text']!r}")
    assert again["text"] == ""  # stored own lines are never re-offered as novel

    print("\n6) TALK: two cues from two lines compose a novel reply")
    r2 = tb.respond("telescope compass")
    show("   you: 'telescope compass'", r2)
    assert r2["mode"] == "composed"
    assert r2["text"] == COMPASS_RINGS and r2["text"] not in TAUGHT
    assert r2["composed"]["sources"] == [TEL, COMPASS]
    assert r2["composed"]["substrate"]["validated"]
    assert r2["composed"]["substrate"]["drive_spikes"] > 0

    print("\n7) REGRESSIONS: single cue recalls whole; stranger never fakes")
    r3 = tb.respond("telescope?")
    show("   you: 'telescope?'", r3)
    assert r3["mode"] == "recall" and r3["text"] == TEL
    r4 = tb.respond("qxzvblorp")
    show("   you: 'qxzvblorp'", r4)
    assert r4["mode"] != "recall" and r4["mode"] != "composed"
    assert r4["cue_token"] is None and r4.get("composed") is None
    assert r4["text"] in (TAUGHT | {TEL_NORTH, COMPASS_RINGS,
                                   "telescope compass", "telescope?"})

    print(f"\nfinal versions: {tb.memory.memory_versions()}")
    print("OK: composed brain -- novel sentences recombined from learned "
          "fragments with provenance, passing both bag and sequential "
          "gates on the unified pool, whole recall and stranger "
          "rejection unchanged, composition surviving sleep.")


if __name__ == "__main__":
    main()
