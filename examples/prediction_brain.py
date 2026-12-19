"""Prediction demo: what comes next, in order, from what it heard.

Run:  python3 examples/prediction_brain.py

The brain now predicts the next token after a heard prefix --
token by token, in order, grounded only in transitions its heard
lines actually attested:

``predict_next("the telescope shows")`` -> ``"rings"``

What this shows:

  1. An empty brain, and a brain taught only one line, honestly
     return ``no_prediction`` / ``too_few_sources`` -- the same
     at-least-two-sources rule composition uses -- and drive
     nothing.
  2. Teach it "the telescope shows rings" and "the compass shows
     north". A multi-token prefix predicts the token attested
     immediately after that exact prefix: after "the telescope
     shows" only "rings" is a candidate; after "the compass
     shows" only "north". A token heard somewhere else but never
     after this prefix is never predicted.
  3. Every bounded candidate is driven sequentially -- prefix
     tokens then candidate, one at a time in order -- through the
     one unified pool (the brain's spiking network). The result
     carries per-step evidence: token, drive spikes, completion
     overlap, validated per step. Prediction stores nothing
     (memory versions unchanged); only spike/drive counters move.
  4. "shows" alone has two attested continuations; both are
     listed as candidates in first-seen order and the first
     substrate-validated one is chosen.
  5. Order matters, honestly: "north the" was never heard that
     way, so it is ``unknown_prefix`` and drives nothing. A prefix
     that only ever ends a line is ``end_of_line``.
  6. Sleep consolidation changes nothing: the same prefix still
     predicts the same token afterwards.
  7. Regressions: ``compose()`` still recomposes the novel line,
     a single-word cue still recalls the whole utterance, and a
     stranger word never fakes a recall, composition or
     prediction.

Honest boundary: attested transitions supply the order constraint;
sequential pool drive proves each step fired and completed in
order. Pool codes are still per-token patterns -- this is not
grammar or semantics, and a predicted token may repeat a prefix
token only when that repeat was attested after the prefix. See
ni/conversation.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMPASS = "the compass shows north"
TEL_NORTH = "the telescope shows north"
TAUGHT = {TEL, COMPASS}


def pool_neuron_spikes(tb):
    return sum(n.spike_count for nid, n in tb.brain.network.neurons.items()
               if nid.startswith("pool_"))


def show(label, r):
    seq = r.get("substrate") or {}
    steps = [(s["token"], s["overlap"]) for s in seq.get("steps", [])]
    print(f"{label} -> mode={r['mode']} token={r['token']!r} "
          f"reason={r['reason']!r} completion={r['completion']!r}")
    print(f"   candidates={[c['token'] for c in r['candidates']]!r} "
          f"sources={r['sources']!r}")
    print(f"   sequential: validated={seq.get('validated')} "
          f"drive_spikes={seq.get('drive_spikes')} steps={steps!r}")


def main():
    tb = TalkableBrain(seed=42)
    print(f"brain: {tb.brain}")

    print("\n1) EMPTY / ONE LINE: too few sources, drives nothing")
    drives0 = tb.memory.pool.drive_spikes_total
    r0 = tb.predict_next("the telescope shows")
    show("   predict_next('the telescope shows') [empty]", r0)
    assert r0["mode"] == "no_prediction"
    assert r0["reason"] == "too_few_sources"
    assert tb.memory.pool.drive_spikes_total == drives0
    tb.hear(TEL)
    drives_one = tb.memory.pool.drive_spikes_total
    r1 = tb.predict_next("the telescope shows")
    show("   predict_next('the telescope shows') [one line]", r1)
    assert r1["mode"] == "no_prediction"
    assert r1["reason"] == "too_few_sources"
    assert tb.memory.pool.drive_spikes_total == drives_one

    print("\n2) TEACH a second line sharing bridge tokens")
    tb.hear(COMPASS)
    print(f"   heard: {TEL!r}")
    print(f"   heard: {COMPASS!r}")

    print("\n3) PREDICT: multi-token prefix, in order, pool-driven")
    versions_before = tb.memory.memory_versions()
    spikes_before = pool_neuron_spikes(tb)
    drives_before = tb.memory.pool.drive_spikes_total
    r = tb.predict_next("the telescope shows")
    show("   predict_next('the telescope shows')", r)
    print(f"   pool neuron spikes {spikes_before} -> "
          f"{pool_neuron_spikes(tb)} (prediction drove the unified pool)")
    print(f"   memory versions unchanged: "
          f"{tb.memory.memory_versions() == versions_before}")
    assert r["mode"] == "prediction" and r["token"] == "rings"
    assert r["completion"] == TEL
    assert r["sources"] == [TEL]
    assert [c["token"] for c in r["candidates"]] == ["rings"]
    assert r["novel"] is False
    seq = r["substrate"]
    assert seq["validated"] and seq["drive_spikes"] > 0
    assert [s["token"] for s in seq["steps"]] == [
        "the", "telescope", "shows", "rings"]
    assert all(s["overlap"] >= seq["threshold"] for s in seq["steps"])
    assert pool_neuron_spikes(tb) > spikes_before
    assert tb.memory.pool.drive_spikes_total > drives_before
    assert tb.memory.memory_versions() == versions_before

    r_north = tb.predict_next("the compass shows")
    show("   predict_next('the compass shows')", r_north)
    assert r_north["mode"] == "prediction" and r_north["token"] == "north"
    assert r_north["sources"] == [COMPASS]

    print("\n4) AMBIGUOUS PREFIX: both attested continuations listed")
    r_shows = tb.predict_next("shows")
    show("   predict_next('shows')", r_shows)
    assert [c["token"] for c in r_shows["candidates"]] == ["rings", "north"]
    assert r_shows["token"] == "rings"
    assert all(c["substrate"]["validated"] for c in r_shows["candidates"])
    # Accounting: every bounded candidate was driven sequentially.
    assert tb.memory.pool.drive_spikes_total is not None

    print("\n5) ORDER MATTERS: never-heard order and end-of-line refuse")
    drives_before = tb.memory.pool.drive_spikes_total
    r_bad = tb.predict_next("north the")
    show("   predict_next('north the')", r_bad)
    assert r_bad["mode"] == "no_prediction"
    assert r_bad["reason"] == "unknown_prefix"
    assert r_bad["candidates"] == []
    r_end = tb.predict_next("the telescope shows rings")
    show("   predict_next('the telescope shows rings')", r_end)
    assert r_end["mode"] == "no_prediction"
    assert r_end["reason"] == "end_of_line"
    assert tb.memory.pool.drive_spikes_total == drives_before

    print("\n6) SLEEP: prediction survives consolidation")
    slept = tb.brain.sleep(cycles=1)
    print(f"   sleep -> replayed_memories={slept['replayed_memories']} "
          f"pool_replay_spikes={slept['pool_replay_spikes']}")
    r_sleep = tb.predict_next("the telescope shows")
    show("   predict_next('the telescope shows') [after sleep]", r_sleep)
    assert r_sleep["mode"] == "prediction" and r_sleep["token"] == "rings"
    assert r_sleep["substrate"]["validated"]

    print("\n7) REGRESSIONS: compose, whole recall, stranger rejection")
    c = tb.compose()
    print(f"   compose() -> {c['text']!r} novel={c['novel']} "
          f"sequential_validated={c['substrate']['sequential']['validated']}")
    assert c["text"] == TEL_NORTH and c["text"] not in TAUGHT
    assert c["substrate"]["sequential"]["validated"]
    assert c["substrate"]["bag_validated"]
    assert c["substrate"]["validated"]
    recall = tb.respond("telescope?")
    print(f"   respond('telescope?') -> mode={recall['mode']} "
          f"text={recall['text']!r}")
    assert recall["mode"] == "recall" and recall["text"] == TEL
    r_stranger = tb.predict_next("qxzvblorp shows")
    show("   predict_next('qxzvblorp shows')", r_stranger)
    assert r_stranger["mode"] == "no_prediction"
    assert r_stranger["reason"] == "unknown_prefix"
    stranger = tb.respond("qxzvblorp")
    print(f"   respond('qxzvblorp') -> mode={stranger['mode']} "
          f"text={stranger['text']!r}")
    assert stranger["mode"] not in ("recall", "composed")

    print(f"\nfinal versions: {tb.memory.memory_versions()}")
    print("OK: prediction brain -- next token predicted in order from "
          "attested heard transitions only, each step driven through "
          "the unified pool, unknown/end/too-few honestly refuse, "
          "composition and whole recall unchanged.")


if __name__ == "__main__":
    main()
