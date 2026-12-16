# Checking whether the head is any good

> **Public snapshot note.** This repository does not include `data/router_head.npz`. Where this page says "the shipped head" or "the July head", it means that withheld v1 research head. The contract described is unchanged and applies to any head you supply with `FUGAL_HEAD`.

Three things in this repo can be verified, and they are not the same thing.

| What | How | Needs |
|---|---|---|
| The artifact is well-formed and the decision rule behaves as documented | `python verify/verify_head.py` | nothing — pure numpy, <1s |
| Exactly one model is called per turn, multi-turn included | `python verify/verify_routing.py` | the backbone; mocked worker, $0 |
| **`p_solve` means what it says, and routing beats picking one model** | `python verify/verify_calibration.py --fixture ...` | **a graded fixture this repo does not ship** |

Calibration is a question only for a head whose numbers claim to be chances
(`scores_are_odds: true` in `GET /health`: the research head, subnet protocols 3 and 4). A
subnet protocol 5 head is paid on its real picks (RouterArena's accuracy and cost), not on its
numbers: they order the entries, price included, and are not probabilities (a v5 head can
score every model about 0.48 on every question and still pick well). For such a head only the
last half of the third row applies (do its picks beat one model), and its `p_solve` is
reported as a score (`fugal/router.py`, `scores_are_odds`).

The first two pass on a fresh clone and are wired into CI. The third is the one that
matters most and the one this repo cannot answer by itself, because it needs evidence
rather than code.

## Why the evidence is not here

A row of `W` was learned from one model's measured performance across a large set of
questions. The measuring — running every candidate model over every question and grading
the answers — is the expensive part, the part that has to be trustworthy, and it lives in a
separate research repository that is not public (see the README's "What this does not
claim"). This repo ships the artifact and the code that runs it.

That is an honest split, but it leaves a gap: nothing a stranger can run tells them whether
`0.972` is a real probability or a confident-looking number. `verify_calibration.py` closes
the gap the moment you hand it a fixture — and exporting a held-out fixture reveals far less
than publishing the study.

## The fixture format

JSONL, one question per line. `//` lines and blank lines are skipped.

```json
{"id": "q-0001", "source": "gsm8k/test", "question": "What is 15% of 240?",
 "solved": {"openai/gpt-5.5": 1, "anthropic/claude-sonnet-5": 1, "qwen/qwen3.7-plus": 0}}
```

- `question` — the user turn, exactly as the router would receive it. **Standalone
  questions only.** The head was fit on those; grading follow-up turns measures something
  the router was never built to do.
- `solved` — `1` if that model's answer to that question was graded correct, `0` if not.
  A model is evaluated only if it appears on **every** row; models graded on some rows and
  not others are reported and excluded, because a per-model metric computed over a
  different subset per model is not comparable to the others.
- Any other key is ignored. `id` and `source` are recommended so a surprising number can be
  chased back to a question.

The script refuses to print metrics for a fixture smaller than 50 rows unless you pass
`--allow-tiny`, which exists for checking plumbing, never for quoting.

## Two requirements that decide whether the numbers mean anything

**Held out.** The fixture must contain questions the head was *not* fit on. Evaluating a
logistic head on its own training set reports how well it memorised, in the flattering
direction, with no warning that it is doing so.

**Same conditioning.** Hidden states must come from an unmodified `Qwen/Qwen3-0.6B` under
the same `ROUTER_SYSTEM_PROMPT`, transcript formatted as raw `role: content`, mean-pooled
across all input tokens. `verify_calibration.py` uses the shipped constants automatically,
so this only bites if you are grading against a head you fit under different conditioning —
see docs/HEAD_FORMAT.md.

## Running it

```bash
python verify/verify_calibration.py --fixture data/eval_fixture.jsonl --cache /tmp/h.npz
```

One local forward pass per question, roughly 1–2 s each on a CPU core, no API calls, `$0`.
`--cache` stores the hidden states so re-running at a different `--router-lambda` is
instant — which is the cheapest way to see how much the cost term actually costs you.

With a **v2 head** (docs/HEAD_FORMAT.md) the routing costs are computed from the current
price sheet at load, so record which sheet you evaluated under (`git log
data/models_2026-06.json`) alongside the numbers — re-running after a price refresh can
legitimately change the routed cost column.

## Reading the output

**Per model — AUC and Brier.** AUC asks whether `p_solve` *ranks* correctly: given one
question this model got right and one it got wrong, how often is the right one scored
higher? 0.5 is chance. Brier asks whether the number is the right *size*. A head can rank
well and still be badly scaled, and only the second one breaks the price trade-off, because
`utility = p - λ·mean_cost` compares a probability against dollars.

**Pooled — ECE and the reliability table.** Bins every model×question pair by predicted
`p_solve` and prints the actual solve rate in each bin. This is where "does 0.9 mean 90%"
gets answered. A positive gap means the head is underconfident, negative means over.

**End to end — the table that is the actual claim.** Routed accuracy and cost against:

- **best fixed model (hindsight)** — the single model with the highest accuracy *on this
  fixture*, chosen with the answers in hand. It flatters itself and that is the point: it
  is the honest bar. A router that cannot beat one model picked in hindsight is not earning
  its forward pass.
- **cheapest model always** — the floor on cost.
- **uniformly random model** — the floor on decision quality.
- **per-question oracle** — always picking a model that got it right, if any did. The
  ceiling for *any* router on this fixture. The gap between routed and oracle is the
  headroom a better head could recover.

The script states the result plainly, including when routing loses. If routing gives up
accuracy for cost, it says so and reports the exchange rate rather than declaring victory —
whether that trade is worth taking is a judgement about your workload, not a result.

## Gate C: is a landed subnet head better? (`verify/gate_c.py`)

Parity (`verify/verify_subnet_parity.py`) proves core picks what the subnet scored. It says
nothing about whether those picks are *good*. Gate C asks two questions with $0 data, the
reveals the subnet already publishes:

- **(a)** is the candidate more accurate than the best single v2 model, and at what cost?
- **(b)** is it better than the July head?

```bash
python verify/gate_c.py --head artifacts/heads/<sha256>.npz \
    --reveals-dir reveals/v2/ [--pool pool_v2.json.gz] \
    [--v1-reveals-dir reveals/v1/ --v1-pool pool_v1.json] --json gate_c.json
```

### What the data can measure

| row | source | unbiased for | needs |
|---|---|---|---|
| single model *m* | `exploration` rows assigned *m* | *m*'s accuracy and $/question on the pool at the v2 category mix | nothing |
| candidate, scored | the candidate's own `routing_decisions`, graded by `shared_grades` | the candidate's accuracy on the same population (scored slices use the same category mix) | the candidate served those epochs, and parity holds |
| candidate, replay | core's picks on exploration questions, kept where the assigned model equals the pick | the same, on exploration questions | `--pool` (prompts are not in reveals) and the backbone |

Exploration is the only sample nobody steers: questions drawn from the pool, models assigned
by a nonce-keyed permutation. Every miner answers the *same* (question, model) pairs each
epoch, so their replicas are averaged into one unit per (epoch, question) before any
interval is computed; counting replicas as independent would shrink the intervals by about
the square root of the miner count, falsely. Failed exploration calls are dropped and
counted; a candidate's own failed calls count as wrong (a user would have got nothing).

Intervals are 95% percentile bootstraps over units. The best single model is chosen in
hindsight on the same rows, which flatters it; that is deliberate, it is the honest bar.

**Sample size is the binding limit.** Exploration is ~5% of a 300-question slice: about 15
units per epoch, about 0.8 per model per epoch over 19 models. After a day (~20 epochs) a
single model has ~16 units and a 95% interval about ±25 points wide. Read an interval that
spans zero as **not resolved**, never as a tie. The script says so in those words.

### The July head cannot be compared on v2 data

The July head scores 17 models; **none of them is on the v2 menu**. On v2 reveals there is not
one graded answer from any model it could pick, so its v2 accuracy is not estimable at $0.
What the script can do (`--v1-*`) is replay it on **v1** exploration, whose menu is exactly its
17 models. That number is printed in its own block: different questions, different models,
different prices. It is context, not a comparison, and must not be quoted as one.

### What only paid calls could answer

Each of these needs worker calls and is **not** done by any script here:

- the July head and the candidate on the **same** questions: run the July head's picks on a v2
  question sample (≈ 1 call per question; the 17 old models' prices are in
  `data/models_2026-06.json`);
- **product conditions**: the house `WORKER_SYSTEM_PROMPT`, no pinned `reasoning` setting, live
  rather than pinned prices, and real user traffic rather than benchmark questions;
- a tighter (a) sooner than exploration accrues it: grading the best single model on the
  candidate's scored questions.

Tag any such run `[PAID ~$X]` and get approval first.
