"""Generation demo: a whole line built token by token.

Run:  python3 examples/generated_brain.py

The brain now generates an utterance step by step: starting from
an attested start token, it repeatedly asks ``predict_next`` for
the next token after the exact tokens built so far and appends
the first substrate-validated continuation, until an attested
end of line is reached:

``generate()`` -> ``"the telescope shows rings"``
``generate("a")`` -> ``"a compass shows north"``

What this shows:

  1. An empty brain, and a brain taught only one line, honestly
     return ``no_generation`` / ``too_few_sources`` -- the same
     at-least-two-sources rule composition and prediction use --
     and drive nothing.
  2. Teach it "the telescope shows rings" and "a compass shows
     north". The default start is the first attested start token;
     an explicit distinct start generates the other branch. Every
     step records its prefix, chosen token, candidates tried and
     sequential substrate evidence; generation stops exactly at
     the attested end of line (steps == len(tokens) - 1) and
     stores nothing (memory versions unchanged) while pool
     spike/drive counters move.
  3. Greedy honesty: both generated lines reproduce taught lines
     verbatim, so both report ``novel=False`` -- no crossing is
     promised or faked.
  4. ``say_generated("a")`` speaks the generated line and stores
     it once as the brain's own speech (excluded from future
     sources); a repeat deterministic call returns "" instead of
     duplicating it.
  5. A known token that never starts a line ("rings") and a
     stranger start honestly refuse (``unknown_start``) and drive
     nothing; a too-small ``max_tokens`` refuses with the partial
     tokens/steps as evidence.
  6. Sleep consolidation changes nothing: the same starts still
     generate the same lines afterwards.

Honest boundary: attested transitions still supply which tokens
may follow what; the sequential pool drive proves each step
fired and completed in order with per-token pool codes. This is
greedy stepwise generation over attested transitions, not
grammar or semantics, and ``say()`` volunteers through this
machinery when its weighted pick is an eligible taught source
(see tests/test_say_generation.py). Chat
``respond()`` can also generate a reply this way when composed
and recall both fail (see tests/test_generation_replies.py).
See ni/conversation.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
ACOMPASS = "a compass shows north"


def pool_neuron_spikes(tb):
    return sum(n.spike_count for nid, n in tb.brain.network.neurons.items()
               if nid.startswith("pool_"))


def own_lines(tb):
    return [m.content["text"]
            for m in tb.memory.hippocampus.memories.values()
            if m.content.get("kind") == "chat"
            and m.content.get("speaker") == tb.name]


def show_generated(label, r):
    print(f"{label} -> mode={r['mode']} reason={r['reason']!r} "
          f"text={r['text']!r} tokens={r['tokens']!r}")
    print(f"   start_token={r['start_token']!r} novel={r['novel']} "
          f"sources={r['sources']!r}")
    for s in r["steps"]:
        seq = s["substrate"]
        overlaps = [x["overlap"] for x in seq["steps"]]
        print(f"   step {s['prefix_tokens']!r} -> {s['token']!r} "
              f"candidates={s['candidates']!r} "
              f"validated={seq['validated']} "
              f"drive_spikes={seq['drive_spikes']} overlaps={overlaps!r}")


def main():
    tb = TalkableBrain(seed=42)
    print(f"brain: {tb.brain}")

    print("\n1) EMPTY / ONE LINE: too few sources, drives nothing")
    drives0 = tb.memory.pool.drive_spikes_total
    r0 = tb.generate()
    show_generated("   generate() [empty]", r0)
    assert r0["mode"] == "no_generation"
    assert r0["reason"] == "too_few_sources"
    assert r0["tokens"] == [] and r0["steps"] == []
    assert tb.memory.pool.drive_spikes_total == drives0
    tb.hear(TEL)
    drives_one = tb.memory.pool.drive_spikes_total
    r1 = tb.generate()
    show_generated("   generate() [one line]", r1)
    assert r1["mode"] == "no_generation"
    assert r1["reason"] == "too_few_sources"
    assert tb.memory.pool.drive_spikes_total == drives_one

    print("\n2) TEACH a second line with a distinct start token")
    tb.hear(ACOMPASS)
    print(f"   heard: {TEL!r}")
    print(f"   heard: {ACOMPASS!r}")

    print("\n3) GENERATE: token by token from both starts, pool-driven")
    versions_before = tb.memory.memory_versions()
    spikes_before = pool_neuron_spikes(tb)
    r = tb.generate()
    show_generated("   generate()", r)
    assert r["mode"] == "generated" and r["text"] == TEL
    assert r["start_token"] == "the" and r["novel"] is False
    assert r["sources"] == [TEL] and r["source_indexes"] == [0]
    assert len(r["steps"]) == len(r["tokens"]) - 1
    for step in r["steps"]:
        seq = step["substrate"]
        assert seq["validated"]
        assert [s["token"] for s in seq["steps"]] == (
            step["prefix_tokens"] + [step["token"]])
    r_a = tb.generate("a")
    show_generated("   generate('a')", r_a)
    assert r_a["mode"] == "generated" and r_a["text"] == ACOMPASS
    assert r_a["start_token"] == "a" and r_a["novel"] is False
    assert r_a["sources"] == [ACOMPASS]
    print(f"   pool neuron spikes {spikes_before} -> "
          f"{pool_neuron_spikes(tb)} (generation drove the unified pool)")
    print(f"   memory versions unchanged: "
          f"{tb.memory.memory_versions() == versions_before}")
    assert pool_neuron_spikes(tb) > spikes_before
    assert tb.memory.memory_versions() == versions_before

    print("\n4) SAY_GENERATED: speak once, store own speech once")
    said = tb.say_generated("a")
    print(f"   say_generated('a') -> {said!r}")
    assert said == ACOMPASS
    assert own_lines(tb) == [ACOMPASS]
    sources_now = [t for t, _ in tb._composition_sources()]
    print(f"   future sources still user lines only: {sources_now!r}")
    assert sources_now == [TEL, ACOMPASS]
    again = tb.say_generated("a")
    print(f"   say_generated('a') again -> {again!r} "
          f"(no duplicate own line)")
    assert again == ""
    assert own_lines(tb) == [ACOMPASS]

    print("\n5) UNKNOWN STARTS and MAX_TOKENS: honest refusals")
    drives_before = tb.memory.pool.drive_spikes_total
    r_bad = tb.generate("rings")
    show_generated("   generate('rings') [known token, never a start]",
                   r_bad)
    assert r_bad["mode"] == "no_generation"
    assert r_bad["reason"] == "unknown_start"
    assert r_bad["tokens"] == [] and r_bad["steps"] == []
    r_stranger = tb.generate("qxzvblorp")
    print(f"   generate('qxzvblorp') -> mode={r_stranger['mode']} "
          f"reason={r_stranger['reason']!r} tokens={r_stranger['tokens']!r}")
    assert r_stranger["mode"] == "no_generation"
    assert r_stranger["reason"] == "unknown_start"
    assert tb.memory.pool.drive_spikes_total == drives_before
    assert tb.say_generated("rings") == ""
    assert own_lines(tb) == [ACOMPASS]
    r_max = tb.generate(max_tokens=2)
    show_generated("   generate(max_tokens=2)", r_max)
    assert r_max["mode"] == "no_generation"
    assert r_max["reason"] == "max_tokens"
    assert r_max["tokens"] == ["the", "telescope"]
    assert len(r_max["steps"]) == 1 and r_max["text"] == ""

    print("\n6) SLEEP: generation survives consolidation")
    slept = tb.brain.sleep(cycles=1)
    print(f"   sleep -> replayed_memories={slept['replayed_memories']} "
          f"pool_replay_spikes={slept['pool_replay_spikes']}")
    r_sleep = tb.generate("a")
    show_generated("   generate('a') [after sleep]", r_sleep)
    assert r_sleep["mode"] == "generated" and r_sleep["text"] == ACOMPASS
    assert all(s["substrate"]["validated"] for s in r_sleep["steps"])

    print(f"\nfinal versions: {tb.memory.memory_versions()}")
    print("OK: generation brain -- whole lines built token by token "
          "from attested heard transitions only, each step driven "
          "through the unified pool, greedy verbatim lines honestly "
          "novel=False, own generated speech stored once, "
          "unknown/too-few/max-tokens honestly refuse.")


if __name__ == "__main__":
    main()
