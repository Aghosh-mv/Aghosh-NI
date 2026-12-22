"""Bounded three-source, two-bridge novel-generation probe.

This tests one graph shape: source A crosses into B at a shared
"shows" bridge, then B crosses into C at "sunrise". It proves only
that this exact line set can produce one substrate-validated,
never-stored chain; it is not evidence of grammar or semantics.
"""

import unittest

from ni.conversation import TalkableBrain

A = "the telescope shows rings"
B = "the compass shows north at sunrise colors softly"
C = "sunrise paints distant clouds"
CHAIN = "the telescope shows north at sunrise paints distant clouds"


class TestThreeSourceTwoBridgeProbe(unittest.TestCase):
    def test_novel_generation_chains_two_crossings_across_three_sources(self):
        tb = TalkableBrain(seed=42)
        for line in (A, B, C):
            tb.hear(line)

        stored_before = {
            m.content["text"] for m in tb.memory.hippocampus.memories.values()
            if m.content.get("kind") == "chat"
        }
        result = tb.generate_novel(max_tokens=10, node_budget=64)

        self.assertEqual(result["mode"], "generated_novel")
        self.assertEqual(result["reason"],
                         "attested_transition_crossing_substrate_validated")
        self.assertTrue(result["novel"])
        self.assertEqual(result["text"], CHAIN)
        self.assertNotIn(CHAIN, stored_before)
        self.assertEqual(result["sources"], [A, B, C])
        self.assertEqual(result["source_indexes"], [0, 1, 2])

        steps = result["steps"]
        self.assertEqual([step["token"] for step in steps],
                         ["telescope", "shows", "north", "at", "sunrise",
                          "paints", "distant", "clouds"])
        self.assertEqual([step["crossing"] for step in steps],
                         [False, False, True, False, False, True, False, False])
        self.assertEqual(steps[2]["new_source_indexes"], [1])
        self.assertEqual(steps[5]["new_source_indexes"], [2])
        self.assertTrue(all(step["substrate"]["validated"]
                            for step in steps))

        self.assertEqual(result["crossing"], {
            "step_index": 2,
            "bridge_token": "shows",
            "token": "north",
            "from_source_indexes": [0],
            "from_sources": [A],
            "to_source_indexes": [1],
            "to_sources": [B],
        })
        substrate = result["substrate"]
        self.assertTrue(substrate["validated"])
        self.assertTrue(substrate["bag_validated"])
        self.assertTrue(substrate["sequential"]["validated"])


if __name__ == "__main__":
    unittest.main()
