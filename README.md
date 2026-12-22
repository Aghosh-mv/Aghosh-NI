# NI - Natural Intelligence Project

## Mission
Study the actual human brain. Understand how it computes. Build computational models based on real neuroscience, not LLM pattern matching.

## Core Insight
LLMs predict the next token. Brains do something fundamentally different:
- They maintain a **world model** they can simulate
- They use **causal reasoning** (not correlation)
- They have **embodied grounding** (sensors + actuators)
- They learn through **experience**, not training data
- They are **energy efficient** (20 watts vs megawatts)

## Project Structure

```
natural-intelligence/
├── brain_atlas/          # Mapping brain structures to computation
├── neural_mechanisms/    # How neurons actually compute
├── cognitive_systems/    # High-level brain systems
├── implementations/      # Computational models
├── experiments/          # Testing against brain data
└── research/             # Papers, references, findings
```

## Approach
1. **Understand** - Study what the brain actually does (not what we assume)
2. **Map** - Find computational equivalents for biological mechanisms
3. **Implement** - Build those mechanisms in code
4. **Validate** - Test against actual brain data
5. **Extend** - Use insights to build NEW capabilities

## Talkable brain (free chat on memory)

The current goal is a working brain simulation you can talk to — a
brain engine for the new chatbot method, not a human build:

```python
from ni import NIBrain

brain = NIBrain(name="my_brain")
brain.hear("i like rainroot games")          # teach (full brain loop)
reply = brain.chat("what about rainroot?")   # {"mode": "recall", ...}
print(reply["text"])                          # "i like rainroot games"
print(brain.say())                            # volunteers from memory
```

One word cues the whole remembered utterance (pool pattern
completion over per-word token links). A stranger word never fakes a
recall, and an empty brain stays silent. Only lines taught with
`hear()` are fragment sources for composition, prediction and
generation. Turns through `chat()`/`respond()` are still remembered
for recall, spontaneous replies, sleep/background consolidation
and novelty exclusion, but they are flagged out as fragment
sources: a mere cue prompt supplies no starts, transitions or
finals and never counts toward the two-source minimum. The brain can also
*recombine* fragments of heard lines into a sentence it was never
told verbatim: teach it "the telescope shows rings" and "the compass
shows north" and it can say "the telescope shows north" —
`brain.compose()` (pure, with source provenance) /
`brain.say_composed()`, and a two-word cue from two different lines
in chat gets a novel composed reply (`mode="composed"`, with
pool-substrate evidence in `result["composed"]["substrate"]`).
Candidates are driven through the one unified spiking pool and
must pass BOTH gates, in order, before they are spoken: (1) bag
completion (every token's pattern covered at the pool threshold),
then (2) sequential in-order validation (tokens driven one at a
time, every step at threshold). `result["substrate"]` reports
`validated` (both gates), `bag_validated`,
`sequential` (gate 2 for the chosen/last-tried candidate),
`candidates_tried`, per-candidate `candidate_evidence`, and
`total_drive_spikes` (bag + sequential spikes over every tried
candidate). The brain can also predict
what comes next in order: `brain.predict_next("the telescope shows")`
returns only a token attested immediately after that exact prefix in
a heard line ("rings"), driven token-by-token in order through the
same unified pool, or an honest `no_prediction` for an unknown
prefix, end of line, or too few sources. It can also generate a
whole line stepwise: `brain.generate()` starts at an attested
start token and repeatedly appends the first predict-validated
next token until `predict_next` reports an attested end of line
(`mode="generated"`, per-step substrate evidence in
`result["steps"]`); `brain.say_generated()` speaks a generated
line and stores it as its own speech, never twice. Greedy
generation often reproduces a taught line verbatim and reports
`novel=False` honestly then.
`brain.generate_novel()` instead follows attested last-token
transitions stepwise (every step sequential-validated in order
through the unified pool, the final line also bag-validated) and
returns only a never-stored line that crosses between sources at
a shared bridge token (`mode="generated_novel"`, crossing and
per-step evidence in the result), or an honest
`no_novel_generation` refusal. Before driving, a drive-free mirror
walk of the same attested graph returns `no_novel_crossing` with
zero drives only when it exhausts with no crossing-shaped node, no
depth-bound node and no budget breach -- then the driving search (a
pruned subset) must refuse the same way; crossing searches and
bound/budget refusals still drive exactly as before. Default
`generate()`
behaviour is unchanged, `brain.say_novel()` speaks a novel
crossing on request (stored once as own speech, like
`say_generated()`), and `brain.say()` tries a crossing first
from its weighted pick's seed (see below). In chat, a reply can also come from this
machinery: when composition and recall both fail but an incoming
token is an attested start of a heard line, `respond()` first
tries a never-stored crossing (`mode="generated_novel"`, evidence
in `result["generated_novel"]`) and otherwise generates stepwise
from that start (`mode="generated"`, evidence in
`result["generated"]`) before falling back to a spontaneous
memory; any refusal of both falls through exactly as before.
That is
fragment recombination over attested token transitions, not grammar
or semantics: it needs a shared bridge token between lines.
`say()` itself is generation-driven too: its emotional-weight /
strength pick chooses the seed, and when the picked line is an
eligible hear()-taught source the brain first tries
`generate_novel()` from that seed and speaks a validated
never-stored crossing when one exists, otherwise building the
spoken line stepwise by `generate()` (falling back to the whole
picked utterance on any refusal -- own speech, respond()
prompts, single-source brains and over-long lines keep the old
whole-utterance path).

Chat stays responsive during consolidation
(`ni/memory/versioned.py`): every experience is appended to the log
immediately, a background thread consolidates a *snapshot copy*, and
the consolidated copy is swapped in only between turns, with the
tail logged in the meantime replayed on top — no turn is lost.
`memory.memory_versions()` reports `logged` / `consolidated_up_to` /
`pending`. Run it: `python examples/talkable_brain.py`. Novel
recombination: `python examples/composed_brain.py`. Sequence
prediction: `python examples/prediction_brain.py`. Stepwise generation:
`python examples/generated_brain.py`.

Measured at larger sizes (recorded on the 1-CPU development machine;
machine-dependent, order-of-magnitude only): correctness held at
every probed size -- after a background swap, first/mid/last memories
and tail experiences logged during consolidation are recallable,
versions reconcile, strangers cue nothing, sleep and background
consolidation produce identical replay counts, and a failing
consolidation drops its snapshot and leaves chat serving. Cost grows
faster than memory size: consolidating a snapshot took ~3s at 10
patterns, ~25s at 25 and ~122s at 50 (unified synapses 24,700 /
48,612 / 80,726), the snapshot deepcopy itself 0.7s / 1.9s / 5.3s
(taken synchronously when background consolidation is requested),
and swapping in with 5 tail experiences to replay 2.0s / 7.3s /
16.2s. Each pattern drives the one shared unified network, and on a
single CPU the background thread shares the GIL, so turns during a
large consolidation stay correct but slow. Bounded benchmark:
`python examples/background_load.py`; invariant tests:
`tests/test_background_load.py`.

Identical-output speedup (same 1-CPU development machine; behaviour,
counters and floating-point summation order unchanged -- only wasted
work removed: a prune() fast path, a zero-plasticity STDP fast path,
recently-spiked-first filtering in step(), prefix hoists in the pool
propagate/Hebbian loops, and a bounded memo cache for the pure
_parse_pool_id function): consolidating an n=25 snapshot dropped
from ~14.8s to ~7.1s with identical replayed counts and drive
spikes (25 / 10,340), and canonical generation/search workloads
ran ~1.5-2.4x faster with identical texts, drive calls and spike
totals. The snapshot deepcopy is untouched and still taken
synchronously in request(); consolidation cost beyond these proven
identity cuts remains. Identity pins:
`tests/test_identical_output_speedup.py`.

Consolidation cost with pair storage (probe-first, same machine;
version and behaviour unchanged): with pair patterns live, each
taught 4-token line stores 9 patterns (main + 4 token-links +
4 pair-links), so 2/4/6/8 lines give 18/36/54/72 patterns and
21,040/37,894/51,664/63,708 recurrent synapses. Measured
snapshot / consolidate / swap-with-2-tail-lines times were
0.48/0.94/1.36/2.00s, 2.37/14.12/32.63/61.53s and
4.01/10.37/15.65/18.97s, with first/mid/last/tail recall and
stranger refusal correct at every size -- the synchronous
snapshot deepcopy itself stays comparatively cheap, while replay
consolidation (49,516 strengthenings at n=2,
201,170 at n=8) and tail replay on swap dominate and grow
superlinearly. The one shipped cut removes a dead computation in
`PoolMemory.consolidate`: it completed a 50% subsample via
`_propagate` and discarded the result unused (`_propagate` is
pure read-only scoring, so removal is output-identical -- proven
by a full-state fingerprint over synapses, neurons, patterns,
entries and completions, identical before and after). Post-cut
consolidate times (2.56/14.88/33.81/59.72s) are within noise of
pre-cut, so no timing gain is claimed; the remaining cost is the
spiking replay drive itself. The synchronous snapshot in
`request()` was not moved. Pins:
`tests/test_consolidation_cost.py`.

Completion-threshold calibration (probe-first sweep on the same
machine; default unchanged at 0.35): the pool completion threshold
was swept over 0.0-1.01 on canonical fresh brains (distinct- and
shared-start teach sets, disjoint lines, stranger/false cues,
after sleep, exhausted-seed and own-speech-blocked states). Every
canonical true substrate overlap measured exactly 1.0 -- except one
`predict_next("zebra stripes")` step at 0.978261 -- while
invented-token evidence overlaps measured 0.0 and a stranger pool
cue scored 0.0 at every threshold (stopped by the
`min_cue_overlap` guard, not by this threshold). Chosen lines,
refusals and evidence verdicts are identical for every threshold
in (0, 0.978261]; flips appear only above the measured true
minimum, and at 0.0 a zero-overlap invented step would validate.
So 0.35 sits inside the measured separating plateau, at least
0.35 above the false maximum and at least 0.628 below the true
minimum, and no default change was justified. Margin and flip
pins: `tests/test_threshold_sweep.py`.

Order-blind substrate validation (probe-first; behaviour unchanged):
canonical correct-order, novel-crossing, wrong-order and
unattested-adjacency sequences of attested tokens were driven
through the sequential substrate evidence on fresh distinct-start,
shared-start and disjoint brains, after sleep and in an
own-speech-blocked state -- every attested token overlaps 1.0 per
step in every order (invented tokens still score 0.0). Probe
variants (cumulative-bag cues, completed-set carryover, pair-bag
cues, source-coherent overlap and sequential temporal spiking)
separated nothing: no variant keeps every proven correct line
validated while failing a wrong-order one. Structurally,
token-link patterns are per-field winner sets for
{"speaker", "token", "text"} with no position or transition field,
Hebbian strengthening is symmetric within a pattern, and pool
completion is a function of the cue set alone, so permutation
cannot change a completed set; sequential evidence resets the cue
each step and scores completion, which by design ignores driven
spike state. Carrying order in the substrate would require
storing transition- or position-coded patterns -- a redesign of
what hear() stores, with sleep/background replay and pinned spike
counters in its blast radius -- so order stays enforced by
attested contiguous transitions in candidate search
(predict_next on a wrong-order prefix honestly refuses
unknown_prefix) while substrate evidence reports per-token
completion in the order driven (superseded for steps after the
first by pair-coded storage below). Pins:
`tests/test_order_sensitivity.py`.

Other pool thresholds (probe-first sweep on the same machine;
defaults unchanged at `min_cue_overlap=0.25` and
`propagation_threshold=0.12`): the stranger guard was swept over
0.0-1.01 on canonical fresh brains (distinct/shared/disjoint teach
sets, stranger cues, after sleep, own-speech-blocked). A true
one-token cue covers 16/47 = 0.340425... of its token-link pattern
in every state probed, while a stranger cue's best false ratio over
all patterns is 0.042553... fresh and 0.063829... blocked, so
pool-complete verdicts are identical for every threshold in
(0.063829..., 0.340425...] and 0.25 sits at least 0.186 above the
false maximum and 0.090 below the true minimum. At 0.0 the guard is
erased and a stranger cue falsely completes and recalls (score
0.717391 fresh); above 0.340425... pool complete() itself refuses
the true cue, but fresh chat recall still answers via the
hippocampal fallback, and compose/generate_novel never read this
threshold (identical at 1.01). The propagation threshold was swept
over 0.0-1.01 on the same states plus substrate-evidence surfaces:
chosen lines, refusals and verdicts are identical for every value
in [0.0, 0.34] -- 0.12 sits inside that plateau -- with first flips
for distinct-start predict_next between 0.34 and 0.4, disjoint
predict_next between 0.4 and 0.5, and shared-start surfaces
between 0.5 and 0.65 (these flip points moved up when pair-coded
sequential cues shipped; see below). No value strictly improves separation:
invented tokens and the disjoint crossing token score 0.0 at every
setting, and false first-step propagation scores fresh (max
0.18-0.27) already exceed 0.12, so top-k ranking by score against
the true pattern's units plus the 0.35 completion gate do the
selecting, not this threshold alone. Margin and flip pins:
`tests/test_other_thresholds.py`.

Transition-coded storage probe (probe-first; behaviour unchanged):
following the order-blindness result above, the one honest route --
storing transition-coded patterns -- was probed in simulation on
canonical fresh brains (distinct/shared/disjoint teach sets, after
sleep, own-speech-blocked). Adding pair patterns
{speaker, prev, token, text} alongside the token links and scoring
sequential steps against the matching pair pattern (pair cue or
token-only cue) does separate: correctly attested steps score at
least 0.95082 pair-cued / 0.540984 token-cued fresh and after sleep
(blocked-state true minima 0.770492 / 0.52459), while wrong-order
and unattested-adjacency steps score exactly 0.0 and invented
tokens still refuse. Shipping it, though, rewrites what hear()
stores: a two-line teach grows from 10 patterns / 11,304 synapses /
3,003 teach drive spikes to 18 / 20,572 / 5,421, sleep replay from
10 patterns and 21,718 strengthenings to 18 and 51,260, the
unchanged per-token overlaps dip from exact 1.0 to 0.978723 (0.711111
blocked), and every surface spike total moves (spoken lines stay
identical on probed surfaces; the demos print the counters).
Replacing the token links with prev-coded links instead keeps the
entry count but drops one-word cue ratios from the pinned
0.340425... to 0.25-0.271186 -- exactly on the 0.25 stranger-guard
boundary for some tokens. That chunk shipped the probe pins only.

Pair-coded storage shipped (version 0.15.0): the probe above is
now the shipped sequential substrate. `hear()` stores one
{"speaker", "prev", "token", "text"} pair pattern per attested
adjacency (`prev=""` at line start) alongside the unchanged token
links -- but only for eligible fragment sources: `respond()`
prompts (`_fragment_source=False`) and the brain's own speech
store no pair patterns, so a prompt-only or own-speech-only
adjacency can never become pair evidence, and
`_composition_sources` eligibility/prompt hygiene is unchanged.
Sequential step 0 stays token-cued and token-scored (a lone first
token has no predecessor to test; mid-line fragment prefixes still
work); every later step cues {"prev", "token"} and scores only
pair patterns from eligible sources, so wrong-order and
unattested-adjacency steps score exactly 0.0 on the substrate
itself while correct and crossing steps validate at the unchanged
0.35 (fresh distinct minimum 0.95082, the same after sleep;
own-speech-blocked minimum 0.746032 by the hear-own-speech loop).
Spoken lines/modes on the canonical one-shot surfaces are identical
to the pre-change brain (all seven demo sections: 251 lines before
and after, every spoken mode/text/cue unchanged, 38 changed lines
all counters, versions, spikes or overlaps). The one longitudinal
exception is the repeated single-start `respond()` sequence: its
own-speech blocking flip moves from the fifth "a" turn to the eighth
(seven verbatim recalls first, because user-line pair patterns also
answer a token cue; same crossing, sources and gates at the flip).
The intentional evidence moves are exactly the
probe's measured blast radius: distinct teach 10 -> 18 patterns,
11,304 -> 20,572 synapses, 3,003 -> 5,421 teach drive spikes, sleep
replay 10 -> 18 patterns with 51,260 strengthenings, sequential
steps gain a `prev_token` field, and a token-only cue covers 16/60
of a pair pattern where token-link ratios stay 16/47 (`complete()`
picks the best pattern, so the `min_cue_overlap` margin is
unchanged). Propagation first-flips move up with pair cues
(distinct-start predict flips between 0.65 and 0.8; shared-start
and disjoint surfaces hold even at 1.01 because pair cues
self-cover at least 0.35 with no propagation, and the composed
`respond()` flip now comes from `completion_threshold` 1.01).
Pins: `tests/test_pair_coded_storage.py`, with re-derived pins in
`tests/test_order_sensitivity.py`, `tests/test_threshold_sweep.py`,
`tests/test_other_thresholds.py`, `tests/test_transition_coded_probe.py`
and the turn-eight timing pin in `tests/test_generation_replies.py`.
Still attested adjacency,
not grammar or semantics; the bag gate remains per-token.

Start-pair step-0 probe (probe-first; behaviour unchanged, version
stays 0.15.0): sequential step 0 is still token-scored, so a
sequence starting with an attested-but-non-start token passes
step 0 (shipped [shows, north] validates at [1.0, 0.983871], a
reversed line passes step 0 before failing every pair step).
Scoring step 0 against line-start pair patterns instead (cue
{"prev": "", "token": tok}, eligible pair patterns only) separates
perfectly at the unchanged 0.35 on canonical brains: correct and
crossing starts score 1.0 fresh and after sleep (own-speech-blocked
a=0.762712, the=0.75; disjoint zebra=0.983333), every attested
non-start token scores exactly 0.0, invented tokens 0.0. Shipping
that gate naively, though, also gates predict_next fragment
prefixes -- the same function validates prefix+candidate -- and
flips canonical mid-line predictions: predict_next("shows") and
predict_next("telescope") go from prediction to no_prediction /
no_substrate_validated_candidate (monkeypatch simulation;
generate / generate_novel / compose spoken lines are unchanged
fresh, and those searches already only build from attested
starts). Token-scored step 0 is what lets mid-line fragment
prefixes work by design, so this chunk ships the measured pins
only, with zero behaviour change. Pins:
`tests/test_start_pair_gate.py`.

Scoped start-pair gate shipped (version 0.16.0): sequential
step 0 is pair-scored against eligible line-start pair patterns
(cue {"prev": "", "token": tok}) only when the first token is
attested as a line start in an eligible composition source.
When it is not, step 0 keeps the exact pre-existing token cue
and token scoring bit-identical. That scope is the whole
design: the naive every-sequence gate probed above separated
perfectly at the unchanged 0.35 (correct/crossing starts 1.0
fresh and after sleep, own-speech-blocked a=0.762712 / the=0.75,
disjoint zebra=0.983333, attested non-starts and invented tokens
exactly 0.0) but flipped canonical mid-line predictions
(`predict_next("shows")` and `predict_next("telescope")` from
prediction to no_prediction / no_substrate_validated_candidate).
Mid-line fragment prefixes are not line-start claims, so they
keep token-scored step 0 and judge from the second token on;
line-start generation (compose candidates and the
generate_novel paths always build from attested starts, and
generate prefixes always start at one) now substrate-proves
its first token against line-start pair patterns too.
Every canonical spoken line/mode is identical to the
pre-change brain (fresh distinct/shared/disjoint, after sleep
and own-speech-blocked: predict_next fragments and line-start
prefixes, generate / generate_novel / compose, the repeated
`respond("a")` sequence still crossing at turn 8, and a
ten-turn `say()` sequence). All eight demos exit 0 with 240
lines before and after: seven files byte-identical, and
background_load differs only in timing values (counters,
recall, stranger hits and versions identical). The only
evidence moves are step-0 overlaps on attested-start
sequences: fresh and after sleep still 1.0; own-speech-blocked
a 1.0 -> 0.762712 and the 1.0 -> 0.75; disjoint zebra token-
scored 0.978261 -> pair-scored 0.983333; the replacement-
variant probe brain token-scored 0.779661 -> pair-scored 1.0
-- verdicts unchanged everywhere. Thresholds 0.35 / 0.25 /
0.12 are unchanged, as are prompt/own-speech eligibility
(attested starts are derived from the same eligible
`_composition_sources()`, so prompt-only and own-speech-only
starts get no line-start pair evidence), the PR #17 mirror
semantics and the PR #18 summation order (the change is only
the step-0 dispatch in `_sequential_substrate_evidence`).
Measured pin updates with the gate: the threshold-sweep true
minimum is now 0.983333 (plateau (0, 0.983333], 0.35 at least
0.633 below it), and distinct-start predict_next now holds at
propagation thresholds 0.8 and 1.01 (pair cue self-covers;
a probe holds even at 1000.0 with degraded overlaps still
>= 0.35) instead of flipping between 0.65 and 0.8. Version
bumps to 0.16.0 because the shipped evidence behaviour
changes even though spoken lines do not. Pins:
`tests/test_scoped_start_gate.py`, with re-derived pins in
`tests/test_brain.py` (package version),
`tests/test_order_sensitivity.py` (blocked/disjoint step-0
overlaps), `tests/test_threshold_sweep.py` (zebra margin),
`tests/test_other_thresholds.py` (propagation holds at 0.8
and 1.01) and `tests/test_transition_coded_probe.py`
(replacement-variant step 0). Still attested adjacency, not
grammar or semantics; the bag gate remains per-token.

Scoped-gate longitudinal probe (probe-first; behaviour unchanged,
version stays 0.16.0): PR #26 pinned the scoped start-pair gate on
fresh, one-sleep and own-speech-blocked canonical brains. This chunk
extends those pins longitudinally and ships tests/docs only -- zero
code change, thresholds 0.35 / 0.25 / 0.12 unchanged. Measured:
fresh distinct and disjoint-zebra sequential overlaps are identical
after 1, 2 and 3 sleep cycles with spoken lines/modes unchanged;
own-speech-blocked step 0 stays pair-scored at a=0.762712 /
the=0.75 across one sleep while later pair steps degrade but stay
validated (ACOMP shows 0.754098 -> 0.639344, TEL shows
0.754098 -> 0.557377); prompt-only and own-speech-only zebra stays
refused after sleeps ([0.673913, 0.0, 0.0] and [0.361702, 0.0, 0.0]
token-scored step 0, both pair steps 0.0, generate stays
no_generation / unknown_start). Longitudinal spoken sequences:
respond("a") x24 fresh extends the PR #26 pin with no drift (turns
1-7 recall, turn 8 generated_novel crossing, turns 9-10 recall,
turns 11-24 recall "a"); a sleep after turn 4 removes that crossing
(twelve ACOMP recalls, then recall "a" from turn 13) -- sleep
consolidation changing longitudinal chat behaviour, pinned exactly,
not a code change in this chunk. say() x20 fresh extends the
ten-turn pin (first ten identical) and a sleep after turn 5 leaves
the spoken sequence identical, while after 20 says
generate_novel refuses both seeds (all crossings already own
speech) and ACOMP evidence is degraded but validated -- with the
sleep-mid step-1 overlap (0.571429) differing from fresh (0.698413)
at the same spoken history. Background consolidation: a
deterministic snapshot swapped in with a tail-taught zebra line
replayed leaves ACOMP/TEL at fresh values and zebra validated at
degraded [0.75, 0.786885, 0.766667] (vs [0.983333, 1.0, 1.0] taught
pre-consolidation), unchanged by a second cycle; the threaded
swap speaks the same lines and validates (ACOMP later steps 1.0 in
that call order). Exact overlaps are pinned in probed call order --
pool drives are stateful. Still attested adjacency, not grammar or
semantics; the bag gate remains per-token. Pins:
`tests/test_scoped_longitudinal_probe.py` (8 tests).

Sleep-mid crossing mechanism (probe-first; behaviour unchanged,
version stays 0.16.0): PR #27 measured that a sleep after turn 4
removes the fresh turn-8 novel crossing in repeated respond("a")
and left the mechanism open. This chunk pins it and ships
tests/docs only -- zero code change, thresholds 0.35 / 0.25 /
0.12 unchanged, prompt/own-speech eligibility, the PR #17
mirror semantics and the PR #18 summation order untouched.

Mechanism: recall wins earlier (not candidate gone, not
substrate failure). Fresh, pre-turn-8 the best pool completion
for cue {"token": "a"} flips to the brain's own ACOMP token-link
entry (raw 0.875) as the user entry decays 1.0 -> 0.956522 ->
0.913043 on turns 5-7; _recall_by_tokens filters own speech and
pool recall returns only that single best entry, so recall is
None and respond() reaches generate_novel, which crosses to
"a compass shows rings" (validated CROSS sequential overlaps
[0.762712, 0.746032, 0.754098, 0.533333] in probed call order).
With a sleep after turn 4 the best completion stays the user
ACOMP token-link, frozen at raw 0.956522 before turns 6, 7 and
8 alike -- frozen by sleep replay strengthening (46 patterns
replayed, 118428 strengthenings, synapse count unchanged at
25720, 0 pruned). The crossing candidate still generates and
validates when called directly (generate_novel succeeds, CROSS
[0.762712, 0.746032, 0.754098, 0.766667]), but respond() never
reaches generation because recall wins; turns 9-12 still recall
ACOMP and recall "a" takes over from turn 13, extending to
turn 48 with no crossing (12 ACOMP recalls, then "a" 36 times).
Sleep-position sweep (24 turns each, cycles=1): a sleep at any
point before the crossing removes it -- k=0: 14 ACOMP recalls,
"a" from 15; k=1,2: 13, from 14; k=3,4: 12, from 13; k=5,6: 11,
from 12; k=7: 10, from 11 (same shift turn as fresh, no
crossing); k=8 (after the crossing): crossing at 8 kept, "a"
from 9. Doubling the k=4 sleep (cycles=2) gives the identical
24-turn sequence.

Design decision: tests/docs only, acceptable consolidation
behaviour recorded, not a defect and not a replay fix. At k=0
the taught brain has 18 patterns, all distinct, and no prompts
or own speech exist yet, so replay-dedupe or prompt-exclusion
"fixes" are provably no-ops there, yet the crossing is still
absent (and direct generate_novel still crosses at k=0) -- no
minimal replay change can restore consistency without moving
the canonical sleep evidence pins. Sleep strengthening the
user-taught pattern so recall keeps answering from user memory
longer is the recorded behaviour; the prompt "a" memory
eventually wins (the same endpoint as fresh), direct generation
still crosses, say() sleep-mid spoken lines are unchanged
(PR #27) and blocked-across-sleep evidence degrades but
validates (PR #27). The fresh turn-8 crossing is itself an
emergent own-blocking fallback, not a designed per-turn target.
Exact overlaps are pinned in probed call order -- pool drives
are stateful. Still attested adjacency, not grammar or
semantics; the bag gate remains per-token. Pins:
`tests/test_sleep_mid_crossing.py` (3 tests).

Trigram/context-2 probe (probe-first; behaviour unchanged, version
stays 0.16.0): the shipped sequential gate is pair-coded -- step 0
scoped start-pair, later steps {prev, token} -- so it attests
adjacency only. This chunk measures whether context-2 evidence
beyond attested pairs can separate wrong-context splices from
legitimate novel crossings, and ships tests/docs only: zero code
change, thresholds 0.35 / 0.25 / 0.12 unchanged, prompt/own-speech
eligibility, the PR #17 mirror semantics and the PR #18 summation
order untouched. Simulated trigram scoring (probe/test definition,
nowhere shipped): hypothetical {"prev2", "prev", "token"} entries,
one per distinct taught triple, stored probe-only after hear();
each candidate step drives the {prev2, prev, token} cue and takes
the best live completion overlap over entries matching the fields
exactly (hard; 0.0 if none) -- the same method _best_pair_overlap
uses for pairs, with prev2="" before position 1. A soft variant
scores a prev+token match at overlap * (2/3) when prev2 does not
match.

Canonical teach ("a compass shows north" + "the telescope shows
rings"), fresh and after 1 sleep (cycles=1) identically: shipped
pair overlaps are unchanged by sleep (correct lines
[1.0, 0.984127, 0.95082, 0.983871] and all-1.0, crossings
[1.0, 1.0, 1.0, 0.983871] and [1.0, 0.984127, 0.95082, 1.0], reversed
and unattested steps 0.0 after step 0, invented [0.0, 0.0,
0.983871]). Hard trigram keeps the correct lines at 1.0 but scores
exactly 0.0 at the crossing junction of both legitimate novel
crossings ("the telescope shows north", "a compass shows rings") --
their junction triples are unattested by construction -- fresh and
after sleep alike. Soft trigram passes those crossings at junction
0.554113 / 0.54955. A live monkeypatch simulation (sequential
evidence replaced by the simulated scores) confirms the spoken
effect: hard refuses both crossings (no_novel_generation /
no_novel_crossing, verbatim generate still works), soft reproduces
both shipped crossings and the verbatim line exactly.

Splice discrimination, measured honestly: on a taught 4-line grid
(compass/north and telescope/rings bundles, both determiners, both
adverbs) every adjacent pair of all 16 slot recombinations is
attested, and the shipped pair gate passes 16/16 (minima >=
0.777778). Hard trigram passes exactly the 8 lines whose
(noun, shows, value) triple was taught and scores the other 8
junctions exactly 0.0; soft passes 16/16 (unattested junctions
0.488263 / 0.5). So hard trigram separates attested triples from
unattested triples -- it does not separate incoherent splices from
legitimate novel crossings, because both are unattested triples
and both score 0.0, exactly as the canonical crossings do. Soft at
0.35 adds no discrimination over the pair gate on any measured
case (canonical, grid, reversed/invented controls all agree with
pair verdicts). Soft only as ranking would reorder grid candidates
(attested bundles soften to >= 0.855263 step minima, unattested
junctions <= 0.554113) and change shipped grid spoken lines, so it
is not proven safe either; the canonical-crossing (0.54955 /
0.554113) vs grid-splice (0.488263 / 0.5) soft gap is a post-hoc
~0.05 margin on four junction values, not a proven threshold.
Storage cost of the simulation for reference: canonical patterns
18 -> 26, synapses 20572 -> 30098 (grid 44 -> 64 patterns); sleep
replays 26 with 96284 strengthenings on the trigram-added brain.

Design decision: tests/docs only, pair gate stands. A hard trigram
gate at 0.35 kills novelty by construction; soft/ranking variants
either add no discrimination or are unproven against the canonical
spoken lines. The expensive blocked-x30 sleep-2 probe was not
redone (still cap-hit/unpinned, disclosed in PR #27/#28); blocked
state is untouched in this chunk. Exact overlaps are pinned in
probed call order -- pool drives are stateful. Still attested
adjacency-plus-context, not grammar or semantics; the bag gate
remains per-token. Pins: `tests/test_trigram_context_probe.py`
(6 tests).

Soft trigram ranking generalisation probe (probe-first; behaviour
unchanged, version stays 0.16.0): PR #29 left a post-hoc ~0.05 soft
gap on compass/telescope vocab between legitimate crossing
junctions (0.54955 / 0.554113) and grid-splice junctions
(0.488263 / 0.5). This chunk tests whether that margin generalises
to held-out H1 constructions -- determiners this/that, nouns
lantern/mirror, verb glows, values amber/silver, adverbs
brightly/softly, invented token pumpkin -- and ships tests/docs
only: zero code change, thresholds 0.35 / 0.25 / 0.12 unchanged,
prompt/own-speech eligibility, the PR #17 mirror semantics and
the PR #18 summation order untouched. Scoring is the same
simulated definition as PR #29 (probe-only {prev2, prev, token}
entries; hard = exact prev2 match else 0.0; soft = overlap if
prev2 matches else overlap * (2/3)).

Canonical 4-token teach ("this lantern glows amber" + "that mirror
glows silver"), fresh and after 1 sleep identically: the shipped
pair gate passes both correct lines and both value-only crossings
at [1.0, 1.0, 1.0, 1.0], and refuses reversed, unattested-pair and
invented-pumpkin controls. Hard trigram again scores exactly 0.0
at both crossing junctions; soft passes them at 0.533333 /
0.542222. On the held-out 5-token grid (both bundles taught with
both determiners and both adverbs) the pair gate passes all 16
recombinations (minima >= 0.790323), hard trigram passes exactly
the 8 taught-bundle lines, and soft passes 16/16. Grid soft
junctions separate taught from unattested triples widely (taught
0.921053-1.0, unattested 0.5-0.531532, gap 0.389521) -- but that is
taught-vs-unattested, trivially, because soft equals hard when
prev2 matches. The 3-token shape ("lantern glows amber" + "mirror
glows silver") repeats the pattern: pair passes both crossings at
all-1.0, hard junction 0.0, soft junctions 0.54955 / 0.542222;
reversed and invented controls refuse under both scores.

Verdict: the PR #29 margin does not generalise as a
crossing-vs-splice discriminator. Legitimate crossings and bad
splices are both unattested triples and land in the same
~0.50-0.55 soft band: the nearest held-out canonical crossing
(0.533333) sits only 0.001801 above the grid unattested-splice
maximum (0.531532; second crossing gap 0.01069), against the
~0.04955 post-hoc gap in PR #29 -- and that nearest comparison
already crosses different teach shapes (2-line 4-token canonical
vs 4-line 5-token grid). Simulation storage for reference:
canonical patterns 18 -> 26, synapses 20114 -> 30252 (grid
44 -> 64 patterns, 34244 -> 48410 synapses; 3-token 14 -> 20,
15770 -> 22768); sleep replays 18 with 50646 strengthenings on
the pair brain and 26 with 95212 on the trigram-added canonical
brain, with every canonical value identical after sleep.

Design decision: tests/docs only, pair gate stands, and no future
scoped soft-ranking gate should be built on this margin alone --
any threshold separating held-out crossings from held-out splices
here would be razor-thin and post-hoc. The expensive blocked-x30
sleep-2 probe was not redone (still cap-hit/unpinned, disclosed
in PR #27/#28/#29); blocked state is untouched in this chunk.
Exact overlaps are pinned in probed call order -- pool drives are
stateful. Still attested adjacency-plus-context, not grammar or
semantics; the bag gate remains per-token. Pins:
`tests/test_trigram_soft_ranking_probe.py` (6 tests).

Blocked own-speech x30, two-sleep probe (bounded; tests/docs only,
version stays 0.16.0): PR #27 left the second sleep unpinned after
a monolithic x30 probe hit the 600-second cap. This focused route
kept the same state (30 own hearings of the two canonical taught
lines), but split the two consolidations into separate one-cycle
calls and checked only those two lines at each boundary. The
intermediate brain was serialized between the two investigation
commands, so each bounded half completed below the cap; the test
pins the equivalent single focused sequence.

Both lines were validated before sleep and after each of two cycles,
with no further overlap change on cycle two: ACOMP
`[0.762712, 0.730159, 0.639344, 0.774194]`, telescope
`[0.75, 0.766667, 0.557377, 0.766667]`. Each cycle replayed 168
memories and recorded 377090 pool strengthenings, with zero pruning.
This resolves the repeated-sleep question for this exact x30
canonical state only; it does not generalize to every own-speech
history or more than two cycles. No code behavior or existing
expectation changed. Pin: `tests/test_scoped_longitudinal_probe.py`
(`TestBlockedSecondSleep`).

Three-source, two-bridge generation probe (tests/docs only; production
code and version 0.16.0 unchanged): a bounded three-line construction
uses A "the telescope shows rings", B "the compass shows north at
sunrise colors softly", and C "sunrise paints distant clouds". From
the default start, `generate_novel(max_tokens=10, node_budget=64)`
returns "the telescope shows north at sunrise paints distant clouds".
The path first crosses A to B at `shows` -> `north`, then crosses B
to C at `sunrise` -> `paints`; provenance lists all three sources,
each of the eight generated steps is sequentially validated, and the
final line passes both sequential and bag gates. This pins only this
specific three-line graph shape: attested transitions can support two
source switches in one output, but this is still fragment
recombination, not evidence of grammar or meaning, and does not show
that arbitrary larger source sets generalize. Pin:
`tests/test_three_source_crossing_probe.py`.
