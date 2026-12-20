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
  the pattern-completion case the pool was built for. Utterances
  stored this way are the eligible taught fragment sources for
  ``compose``/``predict_next``/``generate``.
- ``respond(text)``: recall runs *before* the new utterance is stored
  (so the brain does not just echo you). It cues the pool with each
  word of your text and completes to a previously heard utterance.
  If your words cue at least two distinct known tokens from at
  least two different heard lines, it instead recomposes a novel
  line from their fragments (``mode="composed"``, provenance in
  ``result["composed"]``), computed before your turn is stored so
  the prompt cannot pollute the fragments. The incoming turn is
  then stored as a remembered conversation turn: its main
  ``kind="chat"`` memory carries ``"fragment_source": False``, so
  it remains available for recall, spontaneous selection,
  experience logging, sleep/background replay and novelty
  exclusion, but never supplies fragment starts, transitions or
  finals and never counts toward the at-least-two-sources rule.
  Only the main memory is flagged; its per-word token links are
  unchanged, so one-word recall of the turn behaves as before. If a word completes,
  the brain replies with that utterance (``mode="recall"``). If
  composed and recall both fail but an incoming token is an
  attested start of a hear()-taught source, the brain instead
  builds its reply stepwise from that start: first through
  ``generate_novel`` (``mode="generated_novel"``, full evidence
  in ``result["generated_novel"]``) when a never-stored crossing
  validates, otherwise through ``generate``
  (``mode="generated"``, full evidence in
  ``result["generated"]``), still computed before the turn is
  stored; either refusal falls through unchanged. In a
  freshly taught brain an attested-start cue normally recalls
  whole via its token link, so this path fires only in rarer
  states -- e.g. after the brain has said its own lines many
  times, pool completion can land on its own speech (which
  recall excludes) and leave recall empty while generation from
  the same start still validates. If nothing completes -- a
  stranger word -- it
  says something else it remembers (``mode="spontaneous"``), or stays
  silent (``mode="no_memory"``) when it has heard nothing yet. It
  never invents a false recall for a stranger.
- ``say()``: the brain volunteers an utterance from its own memory,
  weighted by emotional weight / strength, and hears itself say it.
  This is the "talks back freely, whatever it likes" path: selection
  from living memory, not a scripted answer table. The weighted
  pick chooses the seed: when the picked utterance is an eligible
  hear()-taught fragment source within the generation bound, the
  brain first tries ``generate_novel`` from the pick's first
  token and speaks a validated never-stored crossing when one
  exists; otherwise the spoken line is built stepwise through
  ``generate`` from the pick's first token (greedy
  first-validated, so a pick sharing its start token with an
  earlier-taught line surfaces that earlier line, exactly as
  ``say_generated(seed)`` already does, once no crossing from
  that start remains);
  every other case -- own speech, respond() prompts, too few
  sources, over-long picks, any generation refusal -- falls back
  to speaking the whole picked utterance unchanged.

- ``compose(cue_token=None)`` / ``say_composed(cue_token=None)``:
  fragment composition. The composer reads the distinct
  hear()-taught user-spoken chat utterances already in hippocampal
  memory (the same texts the per-word token links point at;
  respond() turns live in the same memory but are flagged out as
  fragment sources), tokenizes them with the same
  ``tokenize``, and searches the attested token-to-token transitions
  for the shortest sequence that (1) starts at a learned
  utterance-start token, (2) follows only transitions some heard
  utterance actually attested, (3) ends at a learned
  utterance-final token, (4) repeats no token, (5) is attested by
  at least two distinct source utterances, and (6) was never stored
  verbatim. ``compose`` is pure with respect to memory storage
  (it stores nothing -- memory versions and stored texts are
  unchanged -- although validating a candidate drives the unified
  pool, so spike/drive counters move as evidence); ``say_composed``
  speaks the result and hears it as the brain's own speech, or
  returns "" when nothing composes.

- ``predict_next(prefix)``: sequence-aware next-token prediction.
  Given a heard token prefix (one or more tokens, in order), it
  finds only transitions attested *immediately after that exact
  prefix* in hear()-taught eligible source utterances (same source
  rules as composition: at least two sources overall, respond()
  turns and the brain's own lines excluded), drives the prefix
  tokens and each bounded candidate
  sequentially in order through the one unified pool, and returns
  the first candidate whose every sequential step validates, with
  per-step substrate evidence. Unknown prefixes, end-of-line,
  too-few-sources, or no validated candidate honestly yield
  ``mode="no_prediction"`` -- never a guessed token. A predicted
  token may repeat a prefix token only when that repeat is attested
  after the prefix. Pure with respect to memory storage, like
  ``compose`` (spike/drive counters move as evidence).

- ``generate(start_token=None, max_tokens=12)`` /
  ``say_generated(start_token=None, max_tokens=12)``: stepwise
  generation. Starting from an attested source-start token (the
  first source's first token by default), it repeatedly asks
  ``predict_next`` for the next token after the exact tokens built
  so far and appends the first substrate-validated continuation,
  recording each step's sequential substrate evidence, until
  ``predict_next`` reports ``end_of_line`` (success:
  ``mode="generated"``) or a refusal is carried through honestly
  (``mode="no_generation"``: ``too_few_sources``, ``unknown_start``,
  ``max_tokens``, or a propagated ``predict_next`` reason).
  Greedy first-validated choice per step: novel crossings are not
  promised, and a generated line that reproduces a stored chat
  text verbatim reports ``novel=False`` exactly like ``compose``
  novelty. ``say_generated`` speaks a successful line and hears
  it as the brain's own speech (excluded from future sources,
  never stored twice as own speech); ``generate`` itself stores
  nothing (spike/drive counters move as evidence only).

- ``generate_novel(...)`` / ``say_novel(...)``: novel crossing
  generation.
  Following only attested last-token transitions (not exact
  prefixes), it stepwise builds -- every step sequential-validated
  in order through the unified pool, the complete line also
  bag-validated -- a never-stored line that crosses between two
  hear()-taught sources at a shared bridge token
  (``mode="generated_novel"``, crossing + per-step evidence in the
  result), or an honest ``no_novel_generation``. A drive-free
  mirror pre-check over the same attested graph returns
  ``no_novel_crossing`` with zero drives only when it exhausts
  with no crossing-shaped node, no depth-bound node and no
  budget breach (then the driving search, a pruned subset,
  must refuse the same way; see ``TalkableBrain.generate_novel``);
  every maybe-crossing case still drives exactly as before.
  ``respond``
  uses this through its novel-reply fallback (after composed
  and recall fail, before the verbatim ``generate`` reply);
  ``say_novel`` speaks it on request, and ``say`` tries it
  first from its weighted pick's seed (see the ``say`` bullet
  above). Default ``generate`` behaviour is unchanged and
  verbatim lines are never relabelled novel.

Honest boundary: this is fragment recombination over attested local
transitions, not grammar or semantics. It needs a shared bridge
token between source utterances (disjoint lines cannot recompose),
the candidate search is a deterministic graph search over stored
tokens whose bounded candidates (at most ``candidate_limit`` per
search) must then pass on the unified spiking substrate, in this
order: (1) bag completion -- each candidate drives the pool
neurons in the brain's one network and recurrent completion
must cover every candidate token's stored token-link pattern
at the pool's completion threshold; (2) sequential validation
-- the candidate's tokens are driven one at a time in
candidate order and every step must meet the same threshold.
The first candidate in search order passing BOTH gates wins,
so previously proven choices are preserved when they pass
both, and thresholds/bridges are whatever the heard lines
happen to share. Evidence is in ``result["substrate"]``
(spike counters move, memory storage does not): ``validated``
means both gates passed, ``bag_validated`` is gate 1,
``sequential`` is gate 2 for the chosen (or last tried)
candidate, ``candidates_tried`` counts bounded candidates
evaluated up to and including the chosen one (all of them
when none passes), ``candidate_evidence`` lists every tried
candidate with its own bag/sequential verdicts, and
``total_drive_spikes`` is the sum of bag + sequential drive
spikes over every tried candidate (``drive_spikes`` stays the
reported candidate's bag drive). Sequential drive is pair-coded:
step 0 cues ``{"prev": "", "token": tok}`` and scores only
line-start pair patterns when the first token is attested as a
line start in an eligible source (scoped start-pair gate), and
cues ``{"token": tok}`` scoring the best token-link pattern
when it is not -- a mid-line fragment such as a one-token
``predict_next`` prefix keeps its token-scored first step
bit-identical. Every later step cues ``{"prev": prev,
"token": tok}`` and scores only pair patterns
``{"speaker", "prev", "token", "text"}`` from eligible
sources, so a wrong-order or unattested-adjacency step scores
0.0 on the substrate itself while attested transitions still
supply which tokens may follow what -- neither is grammar or
semantics. ``predict_next`` likewise drives its prefix and
candidates in order with the same scoped pair-coded sequential
evidence: prefixes starting at an attested line start get the
pair-scored first step, mid-line fragment prefixes do not. Composed lines the brain says itself
are stored as its own speech and are excluded as future composition
sources, and a stored composed line is never re-offered as novel.
A talkable memory-brain that can recombine what it heard, not a
language model.
"""

from __future__ import annotations

import random
import re
from collections import deque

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

    def hear(self, text: str, speaker: str = "user",
             _fragment_source: bool = True) -> dict:
        """Hear free text: full brain loop for the utterance, plus a
        token-link memory per word so one word can cue the whole.

        Public ``hear()`` is teaching: the stored main utterance is
        an eligible fragment source for ``compose`` /
        ``predict_next`` / ``generate``. ``_fragment_source`` is
        private plumbing for ``respond``: with ``False`` only the
        main ``kind="chat"`` memory is flagged
        ``"fragment_source": False`` (remembered for recall,
        experience logging, sleep/background replay and novelty,
        but excluded by ``_composition_sources``); the token-link
        memories are unchanged either way. Pair-coded links
        (one ``{"speaker", "prev", "token", "text"}`` pattern
        per attested adjacency, ``prev=""`` at line start) are
        stored only when the line is an eligible fragment source
        and not the brain's own speech, so respond() prompts and
        own speech store no pair patterns and can never attest
        an adjacency.
        """
        text = str(text).strip()
        if not text:
            return {"status": "empty", "text": text, "speaker": speaker,
                    "tokens": []}
        main = {"speaker": speaker, "kind": "chat", "text": text}
        if not _fragment_source:
            main["fragment_source"] = False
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
        # Pair-coded links (shipped after the PR #22 probe): one
        # {"speaker", "prev", "token", "text"} pattern per attested
        # adjacency in this utterance (prev="" at line start), so
        # sequential validation can score a step against the pair
        # pattern its predecessor actually attests. Stored only for
        # eligible fragment sources -- respond() prompts
        # (_fragment_source=False) and the brain's own speech
        # (speaker == self.name) store no pair patterns, so a
        # prompt-only or own-speech-only adjacency can never become
        # pair evidence; _composition_sources eligibility and the
        # main-memory fragment_source flag are unchanged.
        if _fragment_source and speaker != self.name:
            pair_tokens = tokenize(text)
            seen_pairs = set()
            for pos, token in enumerate(pair_tokens):
                prev = pair_tokens[pos - 1] if pos > 0 else ""
                if (prev, token) in seen_pairs:
                    continue
                seen_pairs.add((prev, token))
                self.memory.experience(
                    {"speaker": speaker, "prev": prev, "token": token,
                     "text": text},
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

        The weighted spontaneous pick (emotional weight / strength)
        chooses what comes to mind. When that picked utterance is
        an eligible hear()-taught fragment source of at most
        ``max_tokens=12`` tokens, the existing ``generate_novel``
        is tried first, seeded with the pick's first token: a
        validated never-stored crossing is spoken instead of the
        pick verbatim. Only when no crossing validates (no shared
        bridge token, or every crossing from that start already
        stored as own speech) does the existing ``generate`` run,
        exactly as before (greedy first-validated, so after the
        crossings from a seed are exhausted a shared-start pick
        again surfaces the earlier line ``say_generated(seed)``
        surfaces). Both attempts reuse their per-step substrate
        validation (no duplicated drive logic, pool completion
        threshold unchanged); verbatim lines are never relabelled
        novel.

        Every other case falls back to speaking the whole picked
        utterance unchanged: an empty brain (returns "" --
        silence, not confabulation), fewer than two eligible
        sources, a pick whose text is not an eligible source (the
        brain's own novel speech, a ``respond()`` turn flagged out
        of fragment sources), a pick longer than 12 tokens, or any
        honest ``generate_novel``/``generate`` refusal. What it
        says is then heard by
        the brain itself (speaker = the brain), so its own words
        become memories too; repeats are stored again each time,
        unlike the once-only ``say_generated`` path. Composition
        is still the separate ``say_composed`` path.
        """
        pick = self._spontaneous_pick()
        if pick is None:
            return ""
        text = pick.content["text"]
        chosen = text
        toks = tokenize(text)
        if toks and len(toks) <= 12:
            eligible = {src for src, _ in self._composition_sources()}
            if text in eligible:
                attempt = self.generate_novel(toks[0], max_tokens=12)
                if attempt["mode"] == "generated_novel":
                    chosen = attempt["text"]
                else:
                    attempt = self.generate(toks[0], max_tokens=12)
                    if attempt["mode"] == "generated":
                        chosen = attempt["text"]
        self.hear(chosen, speaker=self.name)
        return chosen

    # -- fragment composition (novel utterances from learned parts) ------
    #
    # Operational definition of "composition" here, deliberately narrow
    # so tests can prove or refute it: a token sequence that starts at
    # a learned utterance-start token, follows only transitions
    # attested by heard user-spoken utterances, ends at a learned
    # utterance-final token, repeats no token, has transitions attested
    # by >= 2 distinct source utterances, and is not any stored chat
    # text (user or brain's own). A candidate also has to pass
    # BOTH gates on the unified pool substrate, in order (see
    # ``_substrate_evidence`` / ``_sequential_substrate_evidence``):
    # (1) bag completion -- bounded candidates are driven through
    # the shared spiking network and pool completion must cover
    # each token's stored token-link pattern; (2) sequential
    # validation -- tokens driven one at a time in candidate
    # order, every step meeting the same threshold. The first
    # candidate passing both in BFS order wins. Nothing semantic
    # is claimed: if two
    # lines share no bridge token, no path can cross between them and
    # composition honestly returns nothing.

    def _composition_sources(self) -> list:
        """Distinct hear()-taught user-spoken chat utterances, in
        heard order.

        Returns ``[(text, tokens_tuple), ...]``. Incoming
        ``respond()`` turns carry ``"fragment_source": False`` on
        their main memory and are skipped here (before dedupe, so
        the same text taught later via ``hear()`` can still become
        a source): they supply no starts, transitions or finals
        and do not count toward the at-least-two-sources rule.
        Memories without the flag (older or directly experienced
        lines) remain eligible. The brain's own utterances
        (``speaker == self.name``) are excluded so a line it once
        composed/said cannot become evidence for composing again;
        duplicate texts collapse to their first hearing.
        """
        sources = []
        seen = set()
        for m in self.memory.hippocampus.memories.values():
            if m.content.get("kind") != "chat":
                continue
            if m.content.get("fragment_source") is False:
                continue
            if m.content.get("speaker") == self.name:
                continue
            text = m.content.get("text")
            if not text or text in seen:
                continue
            seen.add(text)
            tokens = tuple(tokenize(text))
            if len(tokens) < 2:
                continue
            sources.append((text, tokens))
        return sources

    def _stored_chat_texts(self) -> list:
        """Every stored chat text, any speaker (novelty exclusion).

        Deliberately inclusive: respond() turns flagged
        ``fragment_source=False`` are still stored chat texts, so a
        candidate equal to a stored prompt never reports novel.
        """
        return [m.content["text"] for m in self._chat_memories()]

    def _empty_substrate_evidence(self) -> dict:
        """Substrate evidence for a composition attempt that drove nothing."""
        return {
            "validated": False,
            "bag_validated": False,
            "drive_spikes": 0,
            "total_drive_spikes": 0,
            "spiked_units": 0,
            "cue_units": 0,
            "completed_units": 0,
            "token_overlaps": {},
            "min_token_overlap": 0.0,
            "mean_token_overlap": 0.0,
            "threshold": self.memory.pool.completion_threshold,
            "candidates_tried": 0,
            "candidate_evidence": [],
            "sequential": self._empty_sequential_evidence(),
        }

    def _substrate_evidence(self, candidate_tokens) -> dict:
        """Drive a candidate's token patterns through the unified pool.

        The candidate's per-token pool codes (``{"token": tok}`` --
        the subset of each stored token-link pattern that a cue word
        actually presents) are driven through the brain's one spiking
        network (``memory.pool.network``, the same neurons/synapses
        ``perceive``/recall/sleep use) and recurrently completed over
        the pool synapses there. A token counts as substrate-supported
        when the completed set covers at least
        ``pool.completion_threshold`` of its best stored pattern
        for that token (token-link or pair-coded); the candidate
        validates only when every token does.

        This stores nothing: patterns, entries and memory versions
        are unchanged. The network does spike (drive counters and
        neuron spike counts move -- that movement is the evidence),
        and completion sets/scores are deterministic given the pool
        weights (pool-pool plasticity is locked during readout).
        """
        pool = self.memory.pool
        cue_units = set()
        for tok in candidate_tokens:
            cue_units |= set(pool.encode({"token": tok}))
        driven = pool.drive_and_complete(cue_units)
        completed = driven["completed"]
        wanted = set(candidate_tokens)
        best_by_token = {}
        for entry in pool.entries.values():
            tok = entry.content.get("token")
            if tok not in wanted or not entry.pattern:
                continue
            overlap = len(completed & set(entry.pattern)) / len(entry.pattern)
            if overlap > best_by_token.get(tok, 0.0):
                best_by_token[tok] = overlap
        token_overlaps = {tok: round(best_by_token.get(tok, 0.0), 6)
                          for tok in candidate_tokens}
        values = list(token_overlaps.values())
        threshold = pool.completion_threshold
        bag_validated = bool(values) and all(
            v >= threshold for v in values)
        return {
            "validated": bag_validated,
            "bag_validated": bag_validated,
            "drive_spikes": driven["drive_spikes"],
            "spiked_units": driven["spiked_units"],
            "cue_units": driven["cue_units"],
            "completed_units": driven["completed_units"],
            "token_overlaps": token_overlaps,
            "min_token_overlap": min(values) if values else 0.0,
            "mean_token_overlap": (sum(values) / len(values)) if values else 0.0,
            "threshold": threshold,
            "candidates_tried": 1,
            "total_drive_spikes": driven["drive_spikes"],
            "candidate_evidence": [],
            "sequential": self._empty_sequential_evidence(),
        }

    def _empty_sequential_evidence(self) -> dict:
        """Sequential evidence for an attempt that drove nothing in order."""
        return {
            "validated": False,
            "steps": [],
            "drive_spikes": 0,
            "threshold": self.memory.pool.completion_threshold,
            "candidates_tried": 0,
        }

    def _best_token_overlap(self, token, completed) -> float:
        """Best stored token-link pattern overlap for one token."""
        best = 0.0
        for entry in self.memory.pool.entries.values():
            if entry.content.get("token") != token or not entry.pattern:
                continue
            overlap = len(completed & set(entry.pattern)) / len(entry.pattern)
            if overlap > best:
                best = overlap
        return round(best, 6)

    def _best_pair_overlap(self, prev, token, completed,
                           eligible_texts) -> float:
        """Best eligible pair-coded pattern overlap for one step.

        Only pair patterns whose text is an eligible composition
        source count: pair patterns are stored only for eligible
        hear() lines, and this filter keeps any other stored pair
        pattern (there should be none) from attesting a step.
        """
        best = 0.0
        for entry in self.memory.pool.entries.values():
            if entry.content.get("token") != token or not entry.pattern:
                continue
            if entry.content.get("prev") != prev:
                continue
            if entry.content.get("text") not in eligible_texts:
                continue
            overlap = len(completed & set(entry.pattern)) / len(entry.pattern)
            if overlap > best:
                best = overlap
        return round(best, 6)

    def _sequential_substrate_evidence(self, tokens) -> dict:
        """Drive tokens one at a time, in order, through the unified pool.

        Scoped start-pair gate at step 0: when the first token
        is attested as a line start in an eligible composition
        source, step 0 drives the line-start pair code
        (``{"prev": "", "token": tok}``) and scores only
        eligible line-start pair patterns (``prev=""``), so a
        line-start generation/composition sequence must
        substrate-prove its start, not just its tokens. When
        the first token is never an eligible line start, step 0
        keeps the shipped token scoring (``{"token": tok}``
        cue, best token-link pattern) bit-identical: a mid-line
        fragment sequence (e.g. a ``predict_next("shows")``
        prefix) is not a line-start claim and no line-start
        pair pattern can exist for it. Every later step drives
        the pair code ``{"prev": prev, "token": tok}`` through
        ``memory.pool.network`` (== ``brain.network``) via
        ``drive_and_complete`` and scores only pair-coded
        patterns ``{"speaker", "prev", "token", "text"}`` whose
        text is an eligible composition source, so a
        wrong-order or unattested-adjacency step scores exactly
        0.0 (no matching pair pattern) while attested steps
        complete at the pool completion threshold; a step
        validates at threshold and the sequence validates only
        when every step does. Each step records ``prev_token``
        (None at position 0). This stores nothing.

        Honest limit: pair patterns attest adjacency, not
        grammar or semantics -- the bag gate remains per-token,
        step 0 is pair-scored only for attested line starts (a
        fragment starting mid-line is judged from its second
        token on), and attested transitions in the caller still
        supply which tokens may follow what.
        """
        pool = self.memory.pool
        threshold = pool.completion_threshold
        tokens = list(tokens)
        sources = self._composition_sources()
        eligible_texts = {text for text, _toks in sources}
        attested_starts = {toks[0] for _text, toks in sources if toks}
        steps = []
        total_spikes = 0
        for position, tok in enumerate(tokens):
            prev = tokens[position - 1] if position > 0 else ""
            if position == 0 and tok in attested_starts:
                cue_units = set(pool.encode({"prev": "", "token": tok}))
            elif position == 0:
                cue_units = set(pool.encode({"token": tok}))
            else:
                cue_units = set(pool.encode({"prev": prev, "token": tok}))
            driven = pool.drive_and_complete(cue_units)
            if position == 0 and tok in attested_starts:
                overlap = self._best_pair_overlap(
                    "", tok, driven["completed"], eligible_texts)
            elif position == 0:
                overlap = self._best_token_overlap(tok,
                                                   driven["completed"])
            else:
                overlap = self._best_pair_overlap(
                    prev, tok, driven["completed"], eligible_texts)
            steps.append({
                "position": position,
                "token": tok,
                "prev_token": prev if position > 0 else None,
                "drive_spikes": driven["drive_spikes"],
                "spiked_units": driven["spiked_units"],
                "cue_units": driven["cue_units"],
                "completed_units": driven["completed_units"],
                "overlap": overlap,
                "validated": overlap >= threshold,
            })
            total_spikes += driven["drive_spikes"]
        return {
            "validated": bool(steps) and all(
                step["validated"] for step in steps),
            "steps": steps,
            "drive_spikes": total_spikes,
            "threshold": threshold,
            "candidates_tried": 1,
        }

    def _search_composition(self, sources=None, cue_token=None,
                            max_tokens=None, node_budget: int = 10000,
                            candidate_limit: int = 4):
        """Breadth-first search for the shortest novel recomposition.

        Successor transitions are ordered cross-source-first (a
        transition attested by a source not yet used on this path
        goes first), then first-seen order, then alphabetical --
        deterministic, so the chosen line is repeatable. Up to
        ``candidate_limit`` qualifying candidates are collected in
        that BFS order (the search still stops at ``node_budget``
        expansions) and each is driven through the unified pool
        substrate through BOTH gates, in order (see
        ``_substrate_evidence`` then
        ``_sequential_substrate_evidence``): (1) bag completion,
        then (2) sequential in-order validation with every step
        at threshold. The first candidate passing both wins, so
        previously proven choices are preserved whenever they
        pass both, and a candidate failing either gate is
        honestly skipped (with its evidence recorded).
        Returns ``{"tokens": tuple, "source_indexes": [...],
        "substrate": {...}}``; ``tokens`` is empty when no candidate
        exists within bounds or none validates. Raises ``ValueError``
        for a cue that is not exactly one token.
        """
        if cue_token is not None:
            cue_tokens = tokenize(str(cue_token))
            if len(cue_tokens) != 1:
                raise ValueError(
                    "cue_token must be exactly one token, got %r"
                    % (cue_token,))
            cue = cue_tokens[0]
        else:
            cue = None
        if sources is None:
            sources = self._composition_sources()
        if len(sources) < 2:
            return {"tokens": (), "source_indexes": [],
                    "substrate": self._empty_substrate_evidence()}
        if max_tokens is None:
            max_tokens = max(len(toks) for _text, toks in sources)
        stored_seqs = {tuple(tokenize(t))
                       for t in self._stored_chat_texts()}
        starts = []
        ends = set()
        transitions = {}
        order = 0
        for idx, (_text, tokens) in enumerate(sources):
            if tokens[0] not in starts:
                starts.append(tokens[0])
            ends.add(tokens[-1])
            for a, b in zip(tokens, tokens[1:]):
                nxt_map = transitions.setdefault(a, {})
                if b not in nxt_map:
                    nxt_map[b] = {"sources": set(), "order": order}
                    order += 1
                nxt_map[b]["sources"].add(idx)

        def successors(token, used):
            def key(item):
                _nxt, info = item
                cross = 0 if (info["sources"] - used) else 1
                return (cross, info["order"], _nxt)
            return sorted(transitions.get(token, {}).items(), key=key)

        queue = deque()
        visited = set()
        for start in starts:
            path = (start,)
            queue.append((path, frozenset()))
            visited.add(path)
        candidates = []
        expanded = 0
        while queue and len(candidates) < candidate_limit:
            path, used = queue.popleft()
            expanded += 1
            if expanded > node_budget:
                break
            if (len(path) >= 2 and path[-1] in ends and len(used) >= 2
                    and (cue is None or cue in path)
                    and path not in stored_seqs):
                candidates.append(
                    {"tokens": path, "source_indexes": sorted(used)})
                continue
            if len(path) >= max_tokens:
                continue
            for nxt, info in successors(path[-1], used):
                if nxt in path:
                    continue
                new_path = path + (nxt,)
                if new_path in visited:
                    continue
                visited.add(new_path)
                queue.append((new_path, frozenset(used | info["sources"])))
        if not candidates:
            return {"tokens": (), "source_indexes": [],
                    "substrate": self._empty_substrate_evidence()}
        last_evidence = None
        candidate_evidence = []
        total_drive_spikes = 0
        for tried, candidate in enumerate(candidates, start=1):
            # Gate 1 (bag) first, then gate 2 (sequential, in
            # candidate token order). Sequential evidence is
            # computed for every tried bounded candidate -- not
            # only bag-passing ones -- so a no_composition result
            # shows the sequential tries too; ``candidate_limit``
            # bounds this cost (sequential drive is never wired
            # per BFS node). The sequential evidence computed
            # here is reused as the chosen candidate's
            # ``substrate["sequential"]`` -- no candidate is
            # driven twice for the same gate.
            evidence = self._substrate_evidence(candidate["tokens"])
            sequential = self._sequential_substrate_evidence(
                candidate["tokens"])
            bag_validated = evidence["bag_validated"]
            both_validated = (bag_validated
                              and sequential["validated"])
            candidate_total = (evidence["drive_spikes"]
                               + sequential["drive_spikes"])
            total_drive_spikes += candidate_total
            candidate_evidence.append({
                "tokens": list(candidate["tokens"]),
                "text": " ".join(candidate["tokens"]),
                "source_indexes": list(candidate["source_indexes"]),
                "bag_validated": bag_validated,
                "sequential_validated": sequential["validated"],
                "validated": both_validated,
                "drive_spikes": evidence["drive_spikes"],
                "sequential_drive_spikes": sequential["drive_spikes"],
                "total_drive_spikes": candidate_total,
                "token_overlaps": dict(evidence["token_overlaps"]),
                "sequential": sequential,
            })
            evidence["validated"] = both_validated
            evidence["sequential"] = sequential
            evidence["candidates_tried"] = tried
            evidence["candidate_evidence"] = candidate_evidence
            evidence["total_drive_spikes"] = total_drive_spikes
            last_evidence = evidence
            if both_validated:
                candidate["substrate"] = evidence
                return candidate
        return {"tokens": (), "source_indexes": [],
                "substrate": last_evidence}

    def _multi_source_composition(self, tokens: list):
        """Novel recomposition cued by >= 2 distinct known tokens.

        The gate for ``respond``'s composed path: the incoming
        tokens must contain at least two distinct tokens known from
        the composition sources, together cuing at least two
        distinct source utterances. Each known token is then tried
        in order as the search cue; the first novel
        recomposition passing both substrate gates (bag
        completion, then sequential in-order validation) wins. Returns the provenance dict or ``None``.
        Callers must compute this *before* hearing the new turn.
        """
        sources = self._composition_sources()
        if len(sources) < 2:
            return None
        token_sources = {}
        for idx, (_text, toks) in enumerate(sources):
            for tok in set(toks):
                token_sources.setdefault(tok, set()).add(idx)
        known = []
        for tok in tokens:
            if tok in token_sources and tok not in known:
                known.append(tok)
        if len(known) < 2:
            return None
        cued = set()
        for tok in known:
            cued |= token_sources[tok]
        if len(cued) < 2:
            return None
        for tok in known:
            found = self._search_composition(sources=sources,
                                             cue_token=tok)
            if found is not None and found["tokens"]:
                idxs = found["source_indexes"]
                return {
                    "text": " ".join(found["tokens"]),
                    "tokens": list(found["tokens"]),
                    "sources": [sources[i][0] for i in idxs],
                    "source_indexes": idxs,
                    "cue_token": tok,
                    "cue_tokens": known,
                    "substrate": found.get("substrate"),
                }
        return None

    def compose(self, cue_token=None) -> dict:
        """Recompose a novel utterance from learned fragments.

        Sources are the eligible hear()-taught utterances only
        (see ``_composition_sources``): respond() turns are stored
        and included in novelty checks, but flagged out here --
        they supply no fragments and do not count toward the
        two-source minimum.

        Pure with respect to memory storage: stores nothing and
        changes no memory versions or stored texts, and the chosen
        line is deterministic. Validating a candidate does drive
        the unified pool substrate, however -- its pool neurons
        spike in ``brain.network``/``memory.pool.network`` -- so
        spike/drive counters move and are reported as evidence in
        ``result["substrate"]`` (raw spike counts are live
        measurements and may vary between calls; the completed-set
        scores in the same dict are deterministic given the pool
        weights). ``cue_token``, when given, must be exactly one
        token and the result contains it; an unknown cue, too few
        sources, no bridge token, or no candidate passing both
        gates (bag completion, then sequential in-order
        validation; see ``result["substrate"]``) honestly yields
        ``{"text": "", "mode": "no_composition", ...}`` -- never a
        guessed sentence. A multi-token cue raises ``ValueError``.
        """
        if cue_token is not None:
            cue_tokens = tokenize(str(cue_token))
            if len(cue_tokens) != 1:
                raise ValueError(
                    "cue_token must be exactly one token, got %r"
                    % (cue_token,))
            cue = cue_tokens[0]
        else:
            cue = None
        sources = self._composition_sources()
        found = self._search_composition(sources=sources, cue_token=cue)
        if not found or not found["tokens"]:
            substrate = ((found or {}).get("substrate")
                         or self._empty_substrate_evidence())
            return {"text": "", "mode": "no_composition",
                    "cue_token": cue, "tokens": [], "sources": [],
                    "source_indexes": [], "novel": False,
                    "substrate": substrate}
        idxs = found["source_indexes"]
        return {"text": " ".join(found["tokens"]), "mode": "composed",
                "cue_token": cue, "tokens": list(found["tokens"]),
                "sources": [sources[i][0] for i in idxs],
                "source_indexes": idxs, "novel": True,
                "substrate": found["substrate"]}

    def say_composed(self, cue_token=None) -> str:
        """Speak a newly composed line, if one can be composed.

        The candidate passes both substrate gates inside
        ``compose`` (bag completion, then sequential in-order
        validation; pool neurons fire, nothing is stored by
        validating).

        The line is heard by the brain itself (speaker = the
        brain), so it becomes a stored own utterance: excluded as
        a future composition source, and never re-offered as novel.
        Returns "" when nothing composes -- silence, not invention.
        """
        result = self.compose(cue_token=cue_token)
        if not result["text"]:
            return ""
        self.hear(result["text"], speaker=self.name)
        return result["text"]

    def predict_next(self, prefix=None, max_candidates: int = 4) -> dict:
        """Predict what token comes next after a heard prefix, in order.

        ``prefix`` may be a string (tokenized with ``tokenize``; may
        hold several tokens -- unlike the one-token ``compose`` cue)
        or a list/tuple whose every item is exactly one token. An
        empty or missing prefix raises ``ValueError``, as does a
        ``max_candidates`` below 1.

        Candidates are only tokens attested *immediately after that
        exact contiguous prefix* in hear()-taught eligible source
        utterances (the same sources ``compose`` uses: distinct
        ``kind="chat"`` lines not flagged ``fragment_source=False``,
        respond() turns and the brain's own speech excluded, at
        least two source lines overall must exist). A token heard elsewhere but never
        after this prefix is never a candidate -- order is the
        constraint. Candidates are taken in first-seen order across
        sources, bounded by ``max_candidates`` (default 4), and each
        is driven sequentially -- prefix tokens then the candidate,
        one token at a time in order -- through the one unified
        pool substrate (``memory.pool.network`` == ``brain.network``
        via ``drive_and_complete``). The first candidate in that
        order whose every sequential step validates at the pool
        completion threshold is returned; every bounded candidate is
        evaluated so its sequential evidence is exposed in
        ``result["candidates"][*]["substrate"]``.

        Pure with respect to memory storage: stores nothing, memory
        versions and stored texts are unchanged; spike/drive
        counters move as the evidence that the pool actually fired
        in order (see each step in ``result["substrate"]["steps"]``).

        Honest ``no_prediction`` reasons: ``too_few_sources`` (fewer
        than two source lines, same rule as composition),
        ``unknown_prefix`` (prefix never heard contiguously),
        ``end_of_line`` (prefix only ever ends an utterance), and
        ``no_substrate_validated_candidate``. ``novel`` is always
        False: a prediction is an attested heard continuation, never
        a stored-verbatim claim and never semantics. A predicted
        token may repeat a prefix token only when that repeat is
        attested after the prefix -- no general repeated-word
        grammar is claimed. Sequential steps are pair-coded:
        the first step is pair-scored against line-start
        patterns only when the prefix starts at an attested
        line start (scoped start-pair gate) and token-scored
        for mid-line fragment prefixes, while every later step
        is pair-coded, so the substrate itself refuses
        wrong-order/unattested steps; attested transitions
        still supply which token may follow the prefix.
        """
        if (not isinstance(max_candidates, int)
                or isinstance(max_candidates, bool)
                or max_candidates < 1):
            raise ValueError(
                "max_candidates must be a positive integer, got %r"
                % (max_candidates,))
        if prefix is None:
            raise ValueError("prefix is required for predict_next")
        if isinstance(prefix, (list, tuple)):
            tokens = []
            for item in prefix:
                item_tokens = tokenize(str(item))
                if len(item_tokens) != 1:
                    raise ValueError(
                        "each prefix item must be exactly one token, "
                        "got %r" % (item,))
                tokens.append(item_tokens[0])
        else:
            tokens = tokenize(str(prefix))
        if not tokens:
            raise ValueError("prefix must contain at least one token")
        sources = self._composition_sources()
        prefix_text = " ".join(tokens)
        prefix_tuple = tuple(tokens)

        def _no(reason, candidates=None, substrate=None, tried=0,
                attested=False, prefix_indexes=()):
            return {
                "text": "",
                "token": "",
                "next_token": "",
                "mode": "no_prediction",
                "reason": reason,
                "prefix": prefix_text,
                "prefix_tokens": list(tokens),
                "completion": prefix_text,
                "sources": [],
                "source_indexes": [],
                "prefix_sources": [sources[i][0]
                                   for i in prefix_indexes],
                "prefix_source_indexes": list(prefix_indexes),
                "candidates": candidates or [],
                "candidates_tried": tried,
                "substrate": (substrate
                              or self._empty_sequential_evidence()),
                "attested": attested,
                "novel": False,
            }

        if len(sources) < 2:
            return _no("too_few_sources")
        prefix_indexes = []
        cand_map = {}
        cand_order = []
        for idx, (_text, toks) in enumerate(sources):
            for pos in range(len(toks) - len(prefix_tuple) + 1):
                if toks[pos:pos + len(prefix_tuple)] != prefix_tuple:
                    continue
                if idx not in prefix_indexes:
                    prefix_indexes.append(idx)
                nxt_pos = pos + len(prefix_tuple)
                if nxt_pos < len(toks):
                    nxt = toks[nxt_pos]
                    if nxt not in cand_map:
                        cand_map[nxt] = []
                        cand_order.append(nxt)
                    if idx not in cand_map[nxt]:
                        cand_map[nxt].append(idx)
        if not prefix_indexes:
            return _no("unknown_prefix")
        if not cand_order:
            return _no("end_of_line", prefix_indexes=prefix_indexes)
        bounded = cand_order[:max_candidates]
        candidates = []
        for nxt in bounded:
            seq = self._sequential_substrate_evidence(
                list(tokens) + [nxt])
            idxs = cand_map[nxt]
            candidates.append({
                "token": nxt,
                "next_token": nxt,
                "sources": [sources[i][0] for i in idxs],
                "source_indexes": list(idxs),
                "substrate": seq,
                "validated": seq["validated"],
            })
        chosen = None
        for cand in candidates:
            if cand["validated"]:
                chosen = cand
                break
        if chosen is None:
            last = (candidates[-1]["substrate"] if candidates
                    else self._empty_sequential_evidence())
            return _no("no_substrate_validated_candidate",
                       candidates=candidates, substrate=last,
                       tried=len(candidates), attested=True,
                       prefix_indexes=prefix_indexes)
        nxt = chosen["token"]
        return {
            "text": nxt,
            "token": nxt,
            "next_token": nxt,
            "mode": "prediction",
            "reason": "attested_transition_substrate_validated",
            "prefix": prefix_text,
            "prefix_tokens": list(tokens),
            "completion": prefix_text + " " + nxt,
            "sources": list(chosen["sources"]),
            "source_indexes": list(chosen["source_indexes"]),
            "prefix_sources": [sources[i][0] for i in prefix_indexes],
            "prefix_source_indexes": list(prefix_indexes),
            "candidates": candidates,
            "candidates_tried": len(candidates),
            "substrate": chosen["substrate"],
            "attested": True,
            "novel": False,
        }

    def generate(self, start_token=None, max_tokens: int = 12) -> dict:
        """Generate a whole line token by token from a start token.

        Starts at an attested source-start token (first token of
        a hear()-taught eligible source utterance; same
        ``_composition_sources`` rules as
        ``compose``/``predict_next``: at least two distinct
        eligible sources, respond() turns and the brain's own
        lines excluded). ``start_token``,
        when given, must be exactly one token and an attested
        start; the default is the first attested start in
        first-seen order. Empty/multi-token starts and bad
        ``max_tokens`` (non-integer or below 1) raise
        ``ValueError``.

        Each step calls ``predict_next`` once with the exact
        tokens built so far (``max_candidates=4``) and appends
        its first substrate-validated token -- greedy
        first-validated choice per step, so novel crossings are
        not promised. Success requires ``predict_next`` to report
        ``end_of_line`` for the assembled tokens (an attested
        complete line) and returns ``mode="generated"`` with
        text/tokens/novel/start_token/sources/source_indexes/
        steps; each step records the prefix before it, the
        chosen token, the candidates tried, its attesting
        sources, and that step's ``predict_next`` substrate
        evidence (reused, never re-driven). ``novel`` is True
        only when the assembled sequence is not any stored chat
        text (user or brain-own), exactly ``compose`` novelty --
        a verbatim taught line honestly reports ``novel=False``.

        Refusals return ``mode="no_generation"``, empty ``text``,
        and the partial tokens/steps as evidence:
        ``too_few_sources`` and ``unknown_start`` drive nothing;
        ``max_tokens`` means the bound was reached before an
        attested end of line; any other ``predict_next`` reason
        is carried through unchanged.

        Pure with respect to memory storage (versions/texts/
        patterns unchanged; pool spike/drive counters move via
        ``predict_next`` drives as evidence). The chosen text is
        deterministic given the pool weights (raw spike counts
        may vary between calls). Cost grows with steps: one
        ``predict_next`` call per token, each driving up to
        ``max_candidates`` candidates sequentially. Honest
        boundary unchanged: attested transitions still supply
        which tokens may follow what, and sequential drive only
        proves each step fired and completed in order
        (scoped pair-coded: the built prefix always starts at
        an attested line start, so its first step is
        pair-scored). Not grammar or
        semantics;
        ``say`` uses this through its generation-driven
        volunteering path (see ``say``); ``respond`` uses this
        through its generated-reply path when no novel crossing
        validates first (see ``respond``).
        """
        if (not isinstance(max_tokens, int)
                or isinstance(max_tokens, bool) or max_tokens < 1):
            raise ValueError(
                "max_tokens must be a positive integer, got %r"
                % (max_tokens,))
        requested = None
        if start_token is not None:
            start_tokens = tokenize(str(start_token))
            if len(start_tokens) != 1:
                raise ValueError(
                    "start_token must be exactly one token, got %r"
                    % (start_token,))
            requested = start_tokens[0]
        sources = self._composition_sources()

        def _no_generation(reason, tokens=(), start="", steps=(),
                           indexes=()):
            return {"text": "", "mode": "no_generation",
                    "reason": reason, "tokens": list(tokens),
                    "start_token": start, "novel": False,
                    "sources": [sources[i][0] for i in indexes],
                    "source_indexes": list(indexes),
                    "steps": list(steps)}

        if len(sources) < 2:
            return _no_generation("too_few_sources",
                                  start=requested or "")
        starts = []
        for _text, toks in sources:
            if toks[0] not in starts:
                starts.append(toks[0])
        if requested is not None and requested not in starts:
            return _no_generation("unknown_start", start=requested)
        start = requested if requested is not None else starts[0]
        tokens = [start]
        steps = []
        used_indexes = []
        while True:
            result = self.predict_next(list(tokens),
                                       max_candidates=4)
            if result["mode"] != "prediction":
                if result["reason"] == "end_of_line":
                    break
                return _no_generation(result["reason"],
                                      tokens=tokens, start=start,
                                      steps=steps,
                                      indexes=used_indexes)
            if len(tokens) >= max_tokens:
                return _no_generation("max_tokens", tokens=tokens,
                                      start=start, steps=steps,
                                      indexes=used_indexes)
            steps.append({
                "prefix": " ".join(tokens),
                "prefix_tokens": list(tokens),
                "token": result["token"],
                "next_token": result["token"],
                "sources": list(result["sources"]),
                "source_indexes": list(result["source_indexes"]),
                "candidates": [c["token"]
                               for c in result["candidates"]],
                "candidates_tried": result["candidates_tried"],
                "substrate": result["substrate"],
            })
            for idx in result["source_indexes"]:
                if idx not in used_indexes:
                    used_indexes.append(idx)
            tokens.append(result["token"])
        stored_seqs = {tuple(tokenize(t))
                       for t in self._stored_chat_texts()}
        return {"text": " ".join(tokens), "mode": "generated",
                "reason": "attested_transition_stepwise_generated",
                "tokens": list(tokens), "start_token": start,
                "novel": tuple(tokens) not in stored_seqs,
                "sources": [sources[i][0] for i in used_indexes],
                "source_indexes": list(used_indexes),
                "steps": steps}

    def generate_novel(self, start_token=None, max_tokens: int = 12,
                       max_candidates: int = 4,
                       node_budget: int = 10000) -> dict:
        """Generate a novel stepwise line that crosses between sources.

        Companion to ``generate`` (whose defaults are
        unchanged): where ``generate`` follows exact heard prefixes
        via ``predict_next`` and so reproduces a taught line
        verbatim, this path follows only attested *last-token*
        transitions and searches -- depth-first, successors in
        cross-source-first / first-seen / alphabetical order, at
        most ``max_candidates`` per step and ``node_budget``
        expansions -- for a complete line that was never stored
        verbatim and whose path crosses from one eligible
        hear()-taught source into another at a shared bridge token
        (e.g. built "the telescope shows" then "north", attested
        after "shows" in the compass line but never after that
        exact prefix). Same source rules as ``compose`` /
        ``predict_next`` / ``generate``: distinct eligible lines
        only, respond() prompts and the brain's own lines excluded,
        at least two sources overall.

        Every built step is substrate-validated by driving the
        prefix built so far plus the candidate token, one token at
        a time in order, through the one unified pool (the same
        ``_sequential_substrate_evidence`` machinery
        ``predict_next`` uses; pool completion threshold
        unchanged); only validated candidates are ever built on.
        A complete novel crossing must additionally pass the bag
        gate (``_substrate_evidence``: every token's stored
        pattern covered at the same threshold), so the success
        ``result["substrate"]`` is the both-gates evidence shape
        ``compose`` returns. Steps record the exact prefix, the
        chosen token, the bounded candidates at that step, the
        transition's attesting sources, the step's sequential
        evidence, and whether the step crossed into a new source;
        ``result["crossing"]`` identifies the first crossing step
        (bridge token, token, from/to sources). ``novel`` is
        computed exactly as ``compose`` does (not in any stored
        chat text, prompts and own speech included in the
        exclusion) and a success here is novel by construction --
        verbatim lines are never returned or relabelled.

        Refusals return ``mode="no_novel_generation"``, empty
        ``text`` and the deepest partial path as evidence:
        ``too_few_sources`` / ``unknown_start`` drive nothing,
        exactly like ``generate``. Before any drive, a drive-free
        mirror of this search walks the same attested transitions
        (same successor order/bounds, depth bound and node
        budget, substrate validation ignored, so its nodes are a
        superset of the driving search's). Only if that mirror
        exhausts clean -- no acceptance-shaped node (complete,
        multi-source, never-stored ending), no ``max_tokens``
        node, no budget breach -- does it return
        ``no_novel_crossing`` driving nothing: the driving
        search (a pruned subset) would then exhaust with the
        same reason and could not hit the bound or budget
        either. That shortcut refusal carries the deepest graph
        path as ``tokens``/``sources``, empty ``steps`` (nothing
        drove) and the mirror node count; every other mirror
        outcome runs the driving search below unchanged, so
        ``generated_novel`` lines and ``max_tokens`` /
        ``node_budget`` refusals keep their previous evidence.
        ``no_novel_crossing`` (driven form) means the bounded
        search was exhausted (every complete path was verbatim,
        single-source or a dead end); ``max_tokens`` means paths
        reached the token bound without a novel attested ending;
        ``node_budget`` means the expansion budget ran out
        first. Bad ``start_token`` / bounds raise
        ``ValueError`` before anything drives. Repeated tokens
        may be built only where attested as a successor; the
        ``max_tokens`` depth bound and ``node_budget`` guarantee
        termination regardless.

        Pure with respect to memory storage (versions/texts/
        patterns unchanged; pool spike/drive counters move as
        evidence and ``total_drive_spikes`` reconciles with the
        pool's own drive counter delta). Honest boundary
        unchanged: last-token attested transitions supply word
        order and the crossing; bag drive uses per-token pool
        codes and sequential drive is scoped pair-coded (pair
        at the attested start and after it), proving each step
        fired and completed in order --
        not grammar or semantics.
        """
        for value, name in ((max_tokens, "max_tokens"),
                            (max_candidates, "max_candidates"),
                            (node_budget, "node_budget")):
            if (not isinstance(value, int) or isinstance(value, bool)
                    or value < 1):
                raise ValueError(
                    "%s must be a positive integer, got %r"
                    % (name, value))
        requested = None
        if start_token is not None:
            start_tokens = tokenize(str(start_token))
            if len(start_tokens) != 1:
                raise ValueError(
                    "start_token must be exactly one token, got %r"
                    % (start_token,))
            requested = start_tokens[0]
        sources = self._composition_sources()

        def _no(reason, tokens=(), start="", steps=(), used=(),
                tried=0, nodes=0, total=0):
            substrate = self._empty_substrate_evidence()
            substrate["candidates_tried"] = tried
            substrate["total_drive_spikes"] = total
            return {"text": "", "mode": "no_novel_generation",
                    "reason": reason, "tokens": list(tokens),
                    "start_token": start, "novel": False,
                    "sources": [sources[i][0] for i in used],
                    "source_indexes": list(used),
                    "steps": list(steps), "crossing": None,
                    "substrate": substrate,
                    "candidates_tried": tried,
                    "nodes_expanded": nodes,
                    "total_drive_spikes": total}

        if len(sources) < 2:
            return _no("too_few_sources", start=requested or "")
        starts = []
        ends = set()
        transitions = {}
        order = 0
        for idx, (_text, toks) in enumerate(sources):
            if toks[0] not in starts:
                starts.append(toks[0])
            ends.add(toks[-1])
            for a, b in zip(toks, toks[1:]):
                nxt_map = transitions.setdefault(a, {})
                if b not in nxt_map:
                    nxt_map[b] = {"sources": set(), "order": order}
                    order += 1
                nxt_map[b]["sources"].add(idx)
        if requested is not None and requested not in starts:
            return _no("unknown_start", start=requested)
        start = requested if requested is not None else starts[0]
        stored_seqs = {tuple(tokenize(t))
                       for t in self._stored_chat_texts()}

        def successors(token, used):
            def key(item):
                _nxt, info = item
                cross = 0 if (info["sources"] - used) else 1
                return (cross, info["order"], _nxt)
            ordered = sorted(transitions.get(token, {}).items(), key=key)
            return ordered[:max_candidates]

        # Drive-free graph pre-check (conservative shortcut):
        # mirror the DFS below over the same attested transitions
        # -- same successor ordering/bounds, depth bound and node
        # budget -- but ignore substrate validation (every
        # successor assumed built on), so the mirror's node set is
        # a superset of the driving search's. Only a mirror that
        # exhausts clean (stack empties: no acceptance-shaped
        # node, no max_tokens node, no budget breach) proves the
        # driving search must refuse ``no_novel_crossing`` too,
        # so it returns that refusal driving nothing. Any other
        # mirror outcome (acceptance-shaped node, bound hit or
        # budget breach) falls through to the unchanged DFS.
        mirror_nodes = 0
        mirror_hit_bound = False
        mirror_deepest = (start,)
        mirror_deepest_used = ()
        mirror_stack = [((start,), frozenset(), ())]
        while mirror_stack:
            m_tokens, m_used, m_ordered = mirror_stack.pop()
            mirror_nodes += 1
            if mirror_nodes > node_budget:
                break
            if len(m_tokens) > len(mirror_deepest):
                mirror_deepest = m_tokens
                mirror_deepest_used = m_ordered
            if (len(m_tokens) >= 2 and m_tokens[-1] in ends
                    and len(m_used) >= 2
                    and m_tokens not in stored_seqs):
                break
            if len(m_tokens) >= max_tokens:
                mirror_hit_bound = True
                continue
            for m_next, m_info in reversed(
                    successors(m_tokens[-1], m_used)):
                m_sources = sorted(m_info["sources"])
                m_new_ordered = m_ordered + tuple(
                    i for i in m_sources if i not in m_ordered)
                mirror_stack.append(
                    (m_tokens + (m_next,),
                     frozenset(set(m_used) | set(m_sources)),
                     m_new_ordered))
        else:
            if not mirror_hit_bound:
                return _no("no_novel_crossing", tokens=mirror_deepest,
                           start=start, steps=(),
                           used=mirror_deepest_used,
                           tried=0, nodes=mirror_nodes, total=0)

        def _ordered_used(steps):
            ordered = []
            for step in steps:
                for i in step["source_indexes"]:
                    if i not in ordered:
                        ordered.append(i)
            return ordered

        candidates_tried = 0
        total_drive_spikes = 0
        nodes_expanded = 0
        hit_bound = False
        budget_exceeded = False
        deepest_tokens = (start,)
        deepest_steps = []
        deepest_used = ()
        stack = [((start,), [], frozenset())]
        while stack:
            tokens, steps, used = stack.pop()
            nodes_expanded += 1
            if nodes_expanded > node_budget:
                budget_exceeded = True
                break
            if len(tokens) > len(deepest_tokens):
                deepest_tokens = tokens
                deepest_steps = steps
                deepest_used = tuple(_ordered_used(steps))
            if (len(tokens) >= 2 and tokens[-1] in ends
                    and len(used) >= 2 and tokens not in stored_seqs):
                bag = self._substrate_evidence(tokens)
                total_drive_spikes += bag["drive_spikes"]
                if bag["bag_validated"]:
                    ordered = _ordered_used(steps)
                    crossing = None
                    seen_before = []
                    for pos, step in enumerate(steps):
                        new_srcs = [i for i in step["source_indexes"]
                                    if i not in seen_before]
                        if crossing is None and step["crossing"]:
                            crossing = {
                                "step_index": pos,
                                "bridge_token": step["prefix_tokens"][-1],
                                "token": step["token"],
                                "from_source_indexes": list(seen_before),
                                "from_sources": [sources[i][0]
                                                 for i in seen_before],
                                "to_source_indexes": new_srcs,
                                "to_sources": [sources[i][0]
                                               for i in new_srcs],
                            }
                        for i in step["source_indexes"]:
                            if i not in seen_before:
                                seen_before.append(i)
                    bag["validated"] = True
                    bag["sequential"] = steps[-1]["substrate"]
                    bag["candidates_tried"] = candidates_tried
                    bag["total_drive_spikes"] = total_drive_spikes
                    return {"text": " ".join(tokens),
                            "mode": "generated_novel",
                            "reason": ("attested_transition_crossing_"
                                       "substrate_validated"),
                            "tokens": list(tokens),
                            "start_token": start,
                            "novel": tuple(tokens) not in stored_seqs,
                            "sources": [sources[i][0] for i in ordered],
                            "source_indexes": list(ordered),
                            "steps": steps, "crossing": crossing,
                            "substrate": bag,
                            "candidates_tried": candidates_tried,
                            "nodes_expanded": nodes_expanded,
                            "total_drive_spikes": total_drive_spikes}
            if len(tokens) >= max_tokens:
                hit_bound = True
                continue
            bounded = successors(tokens[-1], used)
            cand_tokens = [tok for tok, _info in bounded]
            for nxt, info in reversed(bounded):
                seq = self._sequential_substrate_evidence(
                    list(tokens) + [nxt])
                candidates_tried += 1
                total_drive_spikes += seq["drive_spikes"]
                if not seq["validated"]:
                    continue
                step_sources = sorted(info["sources"])
                new_sources = sorted(set(step_sources) - set(used))
                step = {
                    "prefix": " ".join(tokens),
                    "prefix_tokens": list(tokens),
                    "token": nxt,
                    "next_token": nxt,
                    "sources": [sources[i][0] for i in step_sources],
                    "source_indexes": step_sources,
                    "candidates": list(cand_tokens),
                    "candidates_tried": len(cand_tokens),
                    "crossing": bool(used) and bool(new_sources),
                    "new_source_indexes": new_sources,
                    "substrate": seq,
                }
                stack.append((tokens + (nxt,), steps + [step],
                              frozenset(set(used) | set(step_sources))))
        if budget_exceeded:
            reason = "node_budget"
        elif hit_bound:
            reason = "max_tokens"
        else:
            reason = "no_novel_crossing"
        return _no(reason, tokens=deepest_tokens, start=start,
                   steps=deepest_steps, used=deepest_used,
                   tried=candidates_tried, nodes=nodes_expanded,
                   total=total_drive_spikes)

    def say_generated(self, start_token=None,
                      max_tokens: int = 12) -> str:
        """Speak a stepwise-generated line, if one generates.

        On success the line is heard by the brain itself
        (speaker = the brain), like ``say_composed``: stored as
        its own speech, excluded as a future composition /
        prediction / generation source, and never stored twice
        as own speech -- a repeat deterministic call returns ""
        instead of duplicating it. When generation refuses,
        returns "" and stores nothing.
        """
        result = self.generate(start_token=start_token,
                               max_tokens=max_tokens)
        if not result["text"]:
            return ""
        own_texts = {m.content["text"]
                     for m in self._chat_memories()
                     if m.content.get("speaker") == self.name}
        if result["text"] in own_texts:
            return ""
        self.hear(result["text"], speaker=self.name)
        return result["text"]

    def say_novel(self, start_token=None,
                  max_tokens: int = 12, max_candidates: int = 4,
                  node_budget: int = 10000) -> str:
        """Speak a stepwise novel crossing, if one validates.

        Mirrors ``say_generated`` for the ``generate_novel`` path:
        on success the never-stored crossed line is heard by the
        brain itself (speaker = the brain), stored as its own
        speech and excluded as a future fragment source. When
        novel generation refuses (too few sources, unknown start,
        no crossing, bounds), returns "" and stores nothing.
        ``generate_novel`` never returns a stored text, so a
        repeat call cannot duplicate the same crossing -- it
        either surfaces a further distinct crossing from the same
        start or honestly refuses with "".
        """
        result = self.generate_novel(
            start_token=start_token, max_tokens=max_tokens,
            max_candidates=max_candidates, node_budget=node_budget)
        if not result["text"]:
            return ""
        own_texts = {m.content["text"]
                     for m in self._chat_memories()
                     if m.content.get("speaker") == self.name}
        if result["text"] in own_texts:
            return ""
        self.hear(result["text"], speaker=self.name)
        return result["text"]

    # -- talking back ---------------------------------------------------------

    def respond(self, text: str, speaker: str = "user") -> dict:
        """One chat turn: swap-if-ready, recall, hear, reply.

        Order matters: a finished background consolidation is swapped
        in first (between turns), the multi-source composition
        check, recall and the generation check all run against
        *previous* memories, then your utterance is stored as a
        remembered conversation turn flagged
        ``fragment_source=False`` (recall, sleep, background replay
        and novelty keep it; the fragment-source APIs exclude it --
        teach lines with ``hear()`` for those), then the reply --
        composed from fragments, recalled whole, novel-crossed
        or generated stepwise, or spontaneously chosen -- is
        spoken and stored
        as the brain's own utterance.

        The generation checks run only when composition and recall
        both failed: they seed with the first incoming token that
        is an attested start of an eligible hear()-taught source.
        A never-stored crossing is tried first (``generate_novel``,
        ``max_tokens=12``): only a successful novel crossing
        becomes a ``mode="generated_novel"`` reply (its full
        evidence, crossing included, in
        ``result["generated_novel"]``, ``cue_token`` the seed,
        ``novel`` True by construction). Otherwise ``generate``
        (``max_tokens=12``) is tried exactly as before: only a
        successful ``generate`` becomes a ``mode="generated"``
        reply (evidence in ``result["generated"]``); any honest
        refusal of either falls through to the
        spontaneous/no_memory behaviour unchanged. In a freshly
        taught brain attested-start cues still recall or compose
        first, so this fires only in rarer states (e.g. after the
        brain has said its own lines many times). Generation is
        still following attested transitions in hear()-taught
        lines, not grammar or semantics, and a proven generated
        line may reproduce a taught line verbatim (``novel`` in
        the evidence then reports False).
        """
        swap = self._between_turns()
        heard_text = str(text).strip()
        input_tokens = tokenize(heard_text)
        # Composition is computed before this turn is heard, so the
        # prompt itself cannot make its own recombination look
        # "novel"; the _fragment_source=False below also keeps it
        # out of every later fragment source.
        composed = (self._multi_source_composition(input_tokens)
                    if heard_text else None)
        hit, cue_token = (None, None)
        generated = None
        generated_novel = None
        if composed is None:
            hit, cue_token = self._recall_by_tokens(input_tokens)
        if composed is None and hit is None and heard_text:
            # Generation paths, pre-hear like composed/recall: seed
            # with the first incoming token that is an attested
            # start of an eligible source. A never-stored novel
            # crossing is tried first; only when it honestly
            # refuses does the stepwise verbatim generation run,
            # exactly as before. Any refusal of both falls through
            # to spontaneous below.
            starts = []
            for _text, toks in self._composition_sources():
                if toks[0] not in starts:
                    starts.append(toks[0])
            seed = next((tok for tok in input_tokens
                         if tok in starts), None)
            if seed is not None:
                novel_attempt = self.generate_novel(
                    seed, max_tokens=12)
                if novel_attempt["mode"] == "generated_novel":
                    generated_novel = novel_attempt
                else:
                    attempt = self.generate(seed, max_tokens=12)
                    if attempt["mode"] == "generated":
                        generated = attempt
        if heard_text:
            self.hear(heard_text, speaker=speaker,
                      _fragment_source=False)
        self.turn_count += 1

        recalled = None
        composed_reply = None
        generated_reply = None
        generated_novel_reply = None
        if composed is not None:
            reply = composed["text"]
            mode = "composed"
            cue_token = composed["cue_token"]
            composed_reply = composed
        elif hit is not None:
            reply = hit.content["text"]
            mode = "recall"
            recalled = {"speaker": hit.content.get("speaker"),
                        "text": reply, "cue_token": cue_token}
        elif generated_novel is not None:
            reply = generated_novel["text"]
            mode = "generated_novel"
            cue_token = generated_novel["start_token"]
            generated_novel_reply = generated_novel
        elif generated is not None:
            reply = generated["text"]
            mode = "generated"
            cue_token = generated["start_token"]
            generated_reply = generated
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
            "composed": composed_reply,
            "generated": generated_reply,
            "generated_novel": generated_novel_reply,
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
