"""Tests for opt-in novel crossing generation (generate_novel).

What is being proved, against the live brain:

- ``generate_novel()`` builds a whole line stepwise over attested
  last-token transitions and crosses at a shared bridge token:
  taught "the telescope shows rings" + "the compass shows north",
  it returns "the telescope shows north" with ``novel=True``,
  both sources in provenance, the crossing step identified
  (bridge "shows" -> "north"), every step sequential-validated in
  order through the unified pool, and the complete line also
  bag-validated at the unchanged 0.35 threshold;
- an explicit distinct start ("a") crosses the other way:
  "a compass shows rings";
- purity wrt memory storage (versions/texts/patterns/entries
  unchanged) while drive counters move, and ``total_drive_spikes``
  reconciles exactly with the pool's drive counter delta;
- honest refusals: ``too_few_sources`` / ``unknown_start`` drive
  nothing (like ``generate``); disjoint taught lines exhaust to
  ``no_novel_crossing``; ``max_tokens`` carries the partial path
  and an exact-length bound still succeeds; a tiny
  ``node_budget`` refuses as ``node_budget``; bad starts/bounds
  raise ``ValueError``;
- hygiene and honesty: respond() prompts never become fragment
  sources; a stored crossing line is never re-offered as novel
  (the search backtracks to the other crossing); default
  ``generate``/``compose``/``predict_next``/recall behaviour is
  unchanged (verbatim generation still reports ``novel=False``);
- sleep and background-swap persistence, ``NIBrain`` delegation.

Honest boundary unchanged: attested last-token transitions supply
word order and the crossing; sequential/bag drive use per-token
pool codes and prove each step fired and completed in order.
Not grammar or semantics. See ni/conversation.py.
"""

import unittest

from ni.brain import NIBrain
from ni.conversation import TalkableBrain

TEL = "the telescope shows rings"
COMP = "the compass shows north"
ACOMP = "a compass shows north"
TEL_NORTH = "the telescope shows north"
COMP_RINGS = "the compass shows rings"
A_RINGS = "a compass shows rings"
ZEBRA = "zebra stripes glow"


def _taught():
    tb = TalkableBrain(seed=42)
    tb.hear(TEL)
    tb.hear(COMP)
    return tb


def _taught_ab():
    tb = TalkableBrain(seed=42)
    tb.hear(TEL)
    tb.hear(ACOMP)
    return tb


def _chat_texts(tb):
    return {m.content["text"]
            for m in tb.memory.hippocampus.memories.values()
            if m.content.get("kind") == "chat"}


class TestGenerateNovelCrossing(unittest.TestCase):
    """Crossing proofs on shared taught brains (read-only calls)."""

    @classmethod
    def setUpClass(cls):
        cls.tb = _taught()

    def test_default_crosses_at_bridge_into_novel_line(self):
        result = self.tb.generate_novel()
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["reason"],
                         "attested_transition_crossing_"
                         "substrate_validated")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertEqual(result["tokens"], TEL_NORTH.split())
        self.assertEqual(result["start_token"], "the")
        self.assertTrue(result["novel"])
        self.assertNotIn(result["text"], _chat_texts(self.tb))
        self.assertEqual(result["sources"], [TEL, COMP])
        self.assertEqual(result["source_indexes"], [0, 1])

    def test_crossing_evidence_identifies_bridge_step(self):
        result = self.tb.generate_novel()
        crossing = result["crossing"]
        self.assertEqual(crossing["step_index"], 2)
        self.assertEqual(crossing["bridge_token"], "shows")
        self.assertEqual(crossing["token"], "north")
        self.assertEqual(crossing["from_source_indexes"], [0])
        self.assertEqual(crossing["from_sources"], [TEL])
        self.assertEqual(crossing["to_source_indexes"], [1])
        self.assertEqual(crossing["to_sources"], [COMP])
        steps = result["steps"]
        self.assertEqual(len(steps), len(result["tokens"]) - 1)
        self.assertEqual([s["token"] for s in steps],
                         ["telescope", "shows", "north"])
        self.assertEqual([s["crossing"] for s in steps],
                         [False, False, True])
        # Cross-source-first ordering: at the bridge the successor
        # from the other source is tried before the familiar one.
        self.assertEqual(steps[2]["candidates"], ["north", "rings"])
        self.assertEqual(steps[0]["candidates"],
                         ["telescope", "compass"])

    def test_every_step_and_final_line_substrate_validated(self):
        result = self.tb.generate_novel()
        for step in result["steps"]:
            seq = step["substrate"]
            self.assertTrue(seq["validated"])
            self.assertEqual(seq["threshold"], 0.35)
            self.assertEqual(
                [s["token"] for s in seq["steps"]],
                step["prefix_tokens"] + [step["token"]])
            self.assertTrue(all(s["validated"] for s in seq["steps"]))
            self.assertTrue(all(s["overlap"] == 1.0
                                for s in seq["steps"]))
        substrate = result["substrate"]
        self.assertTrue(substrate["validated"])
        self.assertTrue(substrate["bag_validated"])
        self.assertTrue(substrate["sequential"]["validated"])
        self.assertEqual(set(substrate["token_overlaps"].values()),
                         {1.0})
        self.assertGreater(result["candidates_tried"], 0)
        self.assertGreater(result["total_drive_spikes"], 0)

    def test_pure_wrt_storage_and_drive_accounting_reconciles(self):
        tb = _taught()
        pool = tb.memory.pool
        versions_before = tb.memory.memory_versions()
        texts_before = _chat_texts(tb)
        patterns_before = dict(pool.patterns)
        entries_before = set(pool.entries)
        drives_before = pool.drive_spikes_total
        result = tb.generate_novel()
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(tb.memory.memory_versions(), versions_before)
        self.assertEqual(_chat_texts(tb), texts_before)
        self.assertEqual(pool.patterns, patterns_before)
        self.assertEqual(set(pool.entries), entries_before)
        self.assertEqual(pool.drive_spikes_total - drives_before,
                         result["total_drive_spikes"])

    def test_explicit_distinct_start_crosses_other_way(self):
        tb = _taught_ab()
        result = tb.generate_novel("a")
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["text"], A_RINGS)
        self.assertTrue(result["novel"])
        self.assertEqual(result["crossing"]["bridge_token"], "shows")
        self.assertEqual(result["crossing"]["token"], "rings")
        self.assertEqual(result["crossing"]["from_source_indexes"], [1])
        self.assertEqual(result["crossing"]["to_source_indexes"], [0])
        self.assertEqual(result["sources"], [ACOMP, TEL])

    def test_deterministic_chosen_text(self):
        first = self.tb.generate_novel()
        second = self.tb.generate_novel()
        self.assertEqual(first["text"], second["text"])
        self.assertEqual(first["crossing"], second["crossing"])
        self.assertEqual(first["tokens"], second["tokens"])


class TestGenerateNovelRefusals(unittest.TestCase):
    """Honest refusals: drive-nothing cases and bounded searches."""

    def test_too_few_sources_drives_nothing(self):
        empty = TalkableBrain(seed=42)
        drives = empty.memory.pool.drive_calls
        result = empty.generate_novel()
        self.assertEqual(result["mode"], "no_novel_generation")
        self.assertEqual(result["reason"], "too_few_sources")
        self.assertEqual(result["text"], "")
        self.assertEqual(result["tokens"], [])
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["candidates_tried"], 0)
        self.assertIsNone(result["crossing"])
        self.assertEqual(empty.memory.pool.drive_calls, drives)
        one = TalkableBrain(seed=42)
        one.hear(TEL)
        drives = one.memory.pool.drive_calls
        for start in (None, "the"):
            result = one.generate_novel(start)
            self.assertEqual(result["reason"], "too_few_sources")
            self.assertEqual(result["tokens"], [])
        self.assertEqual(one.memory.pool.drive_calls, drives)

    def test_unknown_start_drives_nothing(self):
        tb = _taught()
        pool = tb.memory.pool
        for start in ("shows", "rings", "qxzvblorp"):
            drives = pool.drive_calls
            result = tb.generate_novel(start)
            self.assertEqual(result["mode"], "no_novel_generation")
            self.assertEqual(result["reason"], "unknown_start")
            self.assertEqual(result["start_token"], start)
            self.assertEqual(result["text"], "")
            self.assertEqual(result["tokens"], [])
            self.assertEqual(result["steps"], [])
            self.assertFalse(result["novel"])
            self.assertEqual(pool.drive_calls, drives)

    def test_bad_start_and_bounds_are_errors(self):
        tb = _taught()
        for bad_start in ("", "   ", "the telescope"):
            with self.assertRaises(ValueError):
                tb.generate_novel(bad_start)
        for bad_bound in (0, -1, 1.5, "12", True):
            with self.assertRaises(ValueError):
                tb.generate_novel(max_tokens=bad_bound)
            with self.assertRaises(ValueError):
                tb.generate_novel(max_candidates=bad_bound)
            with self.assertRaises(ValueError):
                tb.generate_novel(node_budget=bad_bound)

    def test_disjoint_lines_exhaust_to_no_novel_crossing(self):
        tb = TalkableBrain(seed=42)
        tb.hear(TEL)
        tb.hear(ZEBRA)
        result = tb.generate_novel("the")
        self.assertEqual(result["mode"], "no_novel_generation")
        self.assertEqual(result["reason"], "no_novel_crossing")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["novel"])
        # Deepest partial path is the verbatim taught line. The
        # drive-free mirror pre-check proves no novel crossing
        # exists within bounds and refuses driving nothing, so
        # steps/candidates/drives are honestly zero (changed
        # expectation, PR #17 probe: mirror exhausted clean in
        # 4 nodes; the driving search previously spent 9 drive
        # calls / 2457 spikes here). Reason, tokens and sources
        # are unchanged. See tests/test_novel_search_cost.py.
        self.assertEqual(result["tokens"], TEL.split())
        self.assertEqual(result["sources"], [TEL])
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["candidates_tried"], 0)
        self.assertEqual(result["total_drive_spikes"], 0)
        self.assertEqual(result["nodes_expanded"], 4)

    def test_max_tokens_refusal_and_exact_length_success(self):
        tb = _taught()
        result = tb.generate_novel(max_tokens=2)
        self.assertEqual(result["mode"], "no_novel_generation")
        self.assertEqual(result["reason"], "max_tokens")
        self.assertEqual(result["text"], "")
        self.assertEqual(result["tokens"], ["the", "telescope"])
        self.assertEqual(len(result["steps"]), 1)
        exact = tb.generate_novel(max_tokens=4)
        self.assertEqual(exact["mode"], "generated_novel")
        self.assertEqual(exact["text"], TEL_NORTH)

    def test_tiny_node_budget_refuses_honestly(self):
        tb = _taught()
        result = tb.generate_novel(node_budget=1)
        self.assertEqual(result["mode"], "no_novel_generation")
        self.assertEqual(result["reason"], "node_budget")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["novel"])


class TestGenerateNovelHygieneAndRegressions(unittest.TestCase):
    """Prompt/own-speech hygiene, honest novelty, unchanged defaults."""

    def test_respond_prompt_never_becomes_a_source(self):
        tb = _taught()
        tb.respond("telescope compass")
        self.assertEqual([t for t, _ in tb._composition_sources()],
                         [TEL, COMP])
        # The composed reply TEL_NORTH is now stored as own speech,
        # so that crossing is spent; the search crosses the other
        # way instead of ever offering a stored line as novel.
        result = tb.generate_novel()
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["text"], COMP_RINGS)
        self.assertTrue(result["novel"])
        self.assertNotIn(result["text"], _chat_texts(tb))

    def test_prompt_only_second_line_still_too_few_sources(self):
        tb = TalkableBrain(seed=42)
        tb.hear(TEL)
        tb.respond(COMP)
        self.assertEqual([t for t, _ in tb._composition_sources()],
                         [TEL])
        drives = tb.memory.pool.drive_calls
        result = tb.generate_novel()
        self.assertEqual(result["reason"], "too_few_sources")
        self.assertEqual(tb.memory.pool.drive_calls, drives)

    def test_stored_crossing_line_is_never_reoffered(self):
        tb = _taught()
        tb.hear(TEL_NORTH)
        result = tb.generate_novel()
        self.assertEqual(result["mode"], "generated_novel")
        self.assertTrue(result["novel"])
        self.assertNotIn(result["text"], {TEL, COMP, TEL_NORTH})
        self.assertEqual(result["text"], COMP_RINGS)

    def test_own_speech_never_becomes_a_source(self):
        tb = _taught_ab()
        self.assertEqual(tb.say_generated("a"), ACOMP)
        self.assertEqual([t for t, _ in tb._composition_sources()],
                         [TEL, ACOMP])
        result = tb.generate_novel("a")
        self.assertEqual(result["text"], A_RINGS)
        self.assertTrue(result["novel"])

    def test_default_surfaces_unchanged(self):
        tb = _taught()
        generated = tb.generate()
        self.assertEqual(generated["mode"], "generated")
        self.assertEqual(generated["text"], TEL)
        self.assertFalse(generated["novel"])
        composed = tb.compose()
        self.assertEqual(composed["mode"], "composed")
        self.assertEqual(composed["text"], TEL_NORTH)
        predicted = tb.predict_next("the telescope shows")
        self.assertEqual(predicted["mode"], "prediction")
        self.assertEqual(predicted["token"], "rings")
        recall = tb.respond("telescope?")
        self.assertEqual(recall["mode"], "recall")
        self.assertEqual(recall["text"], TEL)
        stranger = tb.respond("qxzvblorp")
        self.assertNotEqual(stranger["mode"], "recall")
        self.assertNotEqual(stranger["mode"], "composed")
        self.assertNotEqual(stranger["mode"], "generated")

    def test_sleep_keeps_novel_generation(self):
        tb = _taught_ab()
        slept = tb.brain.sleep(cycles=1)
        self.assertGreater(slept["replayed_memories"], 0)
        result = tb.generate_novel("a")
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["text"], A_RINGS)
        self.assertTrue(result["novel"])

    def test_background_swap_keeps_novel_generation(self):
        tb = _taught_ab()
        started = tb.start_background_consolidation()
        self.assertTrue(started["started"])
        self.assertTrue(tb.wait_background(30))
        reply = tb.respond("compass?")
        self.assertTrue(reply["swap"]["applied"])
        self.assertEqual(reply["mode"], "recall")
        result = tb.generate_novel()
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertTrue(result["novel"])

    def test_nibrain_delegation(self):
        brain = NIBrain(name="direct_novel_generator")
        empty = brain.generate_novel()
        self.assertEqual(empty["mode"], "no_novel_generation")
        self.assertEqual(empty["reason"], "too_few_sources")
        brain.hear(TEL)
        brain.hear(COMP)
        result = brain.generate_novel()
        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["text"], TEL_NORTH)
        self.assertTrue(result["novel"])
        self.assertEqual(result["crossing"]["bridge_token"], "shows")


if __name__ == "__main__":
    unittest.main()
