"""
Talkable brain: free chat wired to pool-associative recall.

The goal (locked in the Aghosh-NI thread): a working brain simulation
you can talk to, that talks back freely like a real mind -- powered by
the brain mechanisms already in this repo, not an LLM wrapper.

How the talkable layer works, honestly:

- ``hear(text)``: the main utterance goes through the full brain loop
  (``NIBrain.perceive``: attention -> spiking network -> modulation ->
  memory). Each word also gets a token-link memory
  ``{"speaker": ..., "token": word, "text": utterance}``, so a single
  word later is a ~33% partial cue for the whole utterance -- exactly
  the pattern-completion case the pool was built for.
- ``respond(text)``: recall runs *before* the new utterance is stored
  (so the brain does not just echo you). It cues the pool with each
  word of your text and completes to a previously heard utterance.
  If a word completes, the brain replies with that utterance
  (``mode="recall"``). If nothing completes -- a stranger word -- it
  says something else it remembers (``mode="spontaneous"``), or stays
  silent (``mode="no_memory"``) when it has heard nothing yet. It
  never invents a false recall for a stranger.
- ``say()``: the brain volunteers an utterance from its own memory,
  weighted by emotional weight / strength, and hears itself say it.
  This is the "talks back freely, whatever it likes" path: selection
  from living memory, not a scripted answer table.

Honest boundary: there is no grammar generation and no novel-sentence
composition yet. Replies are whole remembered utterances chosen by
recall / weighted selection. That is a talkable memory-brain, not a
language model -- and it is the demonstrable step from list-recall
demos to free chat on top of the same pool.
"""

from __future__ import annotations

import random
import re

from .brain import NIBrain
from .memory.versioned import BackgroundConsolidator

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list:
    """Lowercased word tokens of free text (unicode letters/digits)."""
    return _TOKEN_RE.findall(str(text).lower())


class TalkableBrain:
    """A brain you can talk to. Wraps (or creates) an ``NIBrain``."""

    def __init__(self, brain=None, name: str = "talkable_brain",
                 seed: int = 42, **brain_kwargs):
        if brain is None:
            brain = NIBrain(name=name, **brain_kwargs)
        self.brain = brain
        self.name = brain.name
        self._rng = random.Random(seed)
        self.turn_count = 0
        self._consolidator = None

    # -- plumbing ---------------------------------------------------------

    @property
    def memory(self):
        return self.brain.memory

    def start_background_consolidation(self) -> dict:
        """Start consolidating a snapshot in the background.

        Chat keeps serving from the live memory; the consolidated
        copy is swapped in at the start of a later turn.
        """
        if self._consolidator is None:
            self._consolidator = BackgroundConsolidator(self.memory)
        started = self._consolidator.request()
        return {"started": started, **self._consolidator.status()}

    def wait_background(self, timeout: float = 30.0) -> bool:
        if self._consolidator is None:
            return True
        return self._consolidator.wait(timeout)

    def background_status(self) -> dict:
        if self._consolidator is None:
            return {"busy": False, "applied_count": 0, "request_count": 0,
                    "last_error": None,
                    "versions": self.memory.memory_versions()}
        return self._consolidator.status()

    def _between_turns(self) -> dict:
        """Swap in a finished consolidation. Only called between turns."""
        if self._consolidator is None:
            return {"applied": False, "reason": "no_consolidator"}
        return self._consolidator.poll()

    # -- hearing ------------------------------------------------------------

    def hear(self, text: str, speaker: str = "user") -> dict:
        """Hear free text: full brain loop for the utterance, plus a
        token-link memory per word so one word can cue the whole."""
        text = str(text).strip()
        if not text:
            return {"status": "empty", "text": text, "speaker": speaker,
                    "tokens": []}
        main = {"speaker": speaker, "kind": "chat", "text": text}
        perceived = self.brain.perceive(main)
        if perceived.get("status") != "processed":
            # Attention gated it out of the loop; chat still stores it,
            # because hearing a turn must never silently drop the turn.
            self.memory.experience(main, emotional_weight=0.6)
        tokens = list(dict.fromkeys(tokenize(text)))
        for token in tokens:
            self.memory.experience(
                {"speaker": speaker, "token": token, "text": text},
                emotional_weight=0.6,
            )
        return {"status": "heard", "text": text, "speaker": speaker,
                "tokens": tokens, "perceived": perceived.get("status")}

    # -- recall / spontaneous selection --------------------------------------

    def _chat_memories(self) -> list:
        return [m for m in self.memory.hippocampus.memories.values()
                if m.content.get("kind") == "chat" and m.content.get("text")]

    def _recall_by_tokens(self, tokens: list):
        """First token (in order) that completes to someone else's
        earlier utterance. The brain's own utterances are excluded so
        it answers from what it was told, not from its own echo."""
        for token in tokens:
            for hit in self.memory.recall_from_cue({"token": token}):
                if hit.content.get("speaker") == self.name:
                    continue
                if hit.content.get("text"):
                    return hit, token
        return None, None

    def _spontaneous_pick(self, exclude_texts=()):
        candidates = [m for m in self._chat_memories()
                      if m.content.get("text") not in exclude_texts]
        if not candidates:
            return None
        weights = [max(0.05, m.emotional_weight) + 0.5 * max(0.0, m.strength)
                   for m in candidates]
        return self._rng.choices(candidates, weights=weights, k=1)[0]

    def say(self) -> str:
        """Volunteer something from memory, whatever comes to mind.

        Weighted by emotional weight / strength. Returns "" when the
        brain has heard nothing yet -- silence, not confabulation.
        What it says is then heard by the brain itself (speaker = the
        brain), so its own words become memories too.
        """
        pick = self._spontaneous_pick()
        if pick is None:
            return ""
        text = pick.content["text"]
        self.hear(text, speaker=self.name)
        return text

    # -- talking back ---------------------------------------------------------

    def respond(self, text: str, speaker: str = "user") -> dict:
        """One chat turn: swap-if-ready, recall, hear, reply.

        Order matters: a finished background consolidation is swapped
        in first (between turns), recall runs against *previous*
        memories, then your utterance is stored, then the reply --
        recalled whole, or spontaneously chosen -- is spoken and
        stored as the brain's own utterance.
        """
        swap = self._between_turns()
        heard_text = str(text).strip()
        hit, cue_token = self._recall_by_tokens(tokenize(heard_text))
        if heard_text:
            self.hear(heard_text, speaker=speaker)
        self.turn_count += 1

        recalled = None
        if hit is not None:
            reply = hit.content["text"]
            mode = "recall"
            recalled = {"speaker": hit.content.get("speaker"),
                        "text": reply, "cue_token": cue_token}
        else:
            pick = self._spontaneous_pick(exclude_texts={heard_text})
            if pick is not None:
                reply = pick.content["text"]
                mode = "spontaneous"
            else:
                reply = ""
                mode = "no_memory"

        if reply:
            self.hear(reply, speaker=self.name)

        return {
            "text": reply,
            "mode": mode,
            "heard": heard_text,
            "cue_token": cue_token,
            "recalled": recalled,
            "swap": swap,
            "versions": self.memory.memory_versions(),
            "turn": self.turn_count,
        }

    def chat(self, text: str, speaker: str = "user") -> dict:
        """Alias for :meth:`respond` -- one free-chat turn."""
        return self.respond(text, speaker=speaker)

    def get_state(self) -> dict:
        state = self.brain.get_state()
        state["talkable"] = {
            "turn_count": self.turn_count,
            "versions": self.memory.memory_versions(),
            "background": self.background_status(),
        }
        return state
