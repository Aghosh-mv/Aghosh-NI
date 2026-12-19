"""Talkable brain demo: talk to it, and it talks back from memory.

Run:  python3 examples/talkable_brain.py

What this shows (the locked main goal: a working brain simulation
you can talk to, that talks back freely like a real mind -- powered
by this repo's mechanisms, not an LLM):

  1. An empty brain says nothing (silence, not confabulation).
  2. Teach it free-form lines; it hears them through the full brain
     loop and stores per-word recall links.
  3. Cue it with one word -> the whole remembered utterance comes
     back (pool pattern completion doing the talking).
  4. A stranger word never fakes a recall; it volunteers something
     real it remembers instead.
  5. Background versioned consolidation: chat keeps serving from
     the live memory while a consolidated copy is prepared; a line
     heard in the meantime (the tail) survives the between-turns
     swap, and older lines still recall afterwards.
  6. ``say()``: the brain volunteers an utterance from its own
     memory, whatever comes to mind.

Honest boundary: the recall / say() paths in this demo reply with
whole remembered utterances chosen by recall / weighted selection.
Novel fragment recombination now exists as a separate path
(``compose`` / ``say_composed``, mode="composed") -- see
examples/composed_brain.py. Either way this is a talkable
memory-brain, not a language model.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ni.conversation import TalkableBrain


def show(label, result):
    print(f"{label} -> mode={result['mode']} text={result['text']!r} "
          f"cue={result['cue_token']!r} versions={result['versions']}")


def main():
    tb = TalkableBrain(seed=42)
    print(f"brain: {tb.brain}")

    print("\n1) EMPTY BRAIN: it has heard nothing, so it says nothing")
    empty_say = tb.say()
    print(f"   say() -> {empty_say!r}")
    assert empty_say == ""

    print("\n2) TEACH it free-form lines")
    tb.hear("i like rainroot games")
    tb.hear("my favourite colour is blue")
    print("   heard: 'i like rainroot games'")
    print("   heard: 'my favourite colour is blue'")

    print("\n3) TALK: one word cues the whole remembered utterance")
    r1 = tb.respond("what about rainroot?")
    show("   you: 'what about rainroot?'", r1)
    r2 = tb.respond("colour?")
    show("   you: 'colour?'", r2)
    assert r1["mode"] == "recall" and r1["text"] == "i like rainroot games"
    assert r2["mode"] == "recall" and r2["text"] == "my favourite colour is blue"

    print("\n4) STRANGER WORD: no fake recall, it volunteers real memory")
    r3 = tb.respond("qxzvblorp")
    show("   you: 'qxzvblorp'", r3)
    assert r3["mode"] != "recall" and r3["cue_token"] is None
    assert r3["text"] in ("i like rainroot games",
                          "my favourite colour is blue")

    print("\n5) BACKGROUND CONSOLIDATION while chat stays live")
    started = tb.start_background_consolidation()
    print(f"   start_background_consolidation -> started={started['started']} "
          f"versions={started['versions']}")
    # A line heard after the snapshot: must survive the swap as tail.
    tb.hear("the telescope shows rings")
    print("   heard during consolidation: 'the telescope shows rings'")
    finished = tb.wait_background(timeout=30)
    print(f"   background finished: {finished}")
    assert finished
    r4 = tb.respond("telescope?")
    show("   you: 'telescope?' (swap happens at start of this turn)", r4)
    print(f"   swap applied={r4['swap'].get('applied')} "
          f"replayed_tail={r4['swap'].get('replayed_tail')}")
    assert r4["swap"].get("applied") is True
    assert r4["mode"] == "recall" and r4["text"] == "the telescope shows rings"
    r5 = tb.respond("rainroot?")
    show("   you: 'rainroot?' (learned before consolidation)", r5)
    assert r5["mode"] == "recall" and r5["text"] == "i like rainroot games"

    print("\n6) SAY: the brain volunteers whatever comes to mind")
    volunteered = tb.say()
    print(f"   say() -> {volunteered!r}")
    assert volunteered in ("i like rainroot games",
                           "my favourite colour is blue",
                           "the telescope shows rings")

    print(f"\nfinal versions: {tb.memory.memory_versions()}")
    print("OK: talkable brain -- one-word cues recall whole utterances, "
          "strangers never fake a recall, background consolidation swaps "
          "between turns without losing a line, and say() volunteers "
          "from memory.")


if __name__ == "__main__":
    main()
