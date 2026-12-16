# The router head: `data/router_head.npz`

> **Public snapshot note.** This repository does not include `data/router_head.npz`. Where this page says "the shipped head" or "the July head", it means that withheld v1 research head. The contract described is unchanged and applies to any head you supply with `FUGAL_HEAD`.

73 KB. This is the only trained artifact in the repo; everything else is code. The design
principle: **everything the routing decision conditions on is declared inside this file**
— the code reads the declarations and behaves accordingly, so upgrading routing behaviour
means shipping a new head, never editing code.

```
W                (17, 1024)  float32   one independent logistic row per model
b                (17,)       float32   per-model bias
models           (17,)       <U29      OpenRouter model ids, index-aligned to every array
lam              scalar      float64   cost sensitivity; the shipped head is 1.0

# v2 heads (current format)
mean_in_tokens   (17,)       float64   mean input tokens per query, measured at fit time
mean_out_tokens  (17,)       float64   mean output tokens per query, measured at fit time
context          scalar      str       "standalone" (default when absent) or "multiturn"

# optional provenance (any head)
backbone_revision scalar     str       HuggingFace commit of the Qwen3-0.6B it was fit on
provenance       scalar      str       free text: fit date, training run, code commit

# v1 heads (the currently shipped head; supported, the server banner says so)
mean_cost        (17,)       float64   mean USD per query, measured at fit-time PRICES
```

Index `i` means the same model in every array. That alignment is the whole contract.

## How it is used

```python
h = hidden_state(question)          # (1024,), mean-pooled hidden state, L2-normalised
p = 1 / (1 + exp(-(W @ h + b)))     # (17,) — P(model i solves this question)
utility = p - lam * mean_cost       # (17,)
worker = models[argmax(utility)]
```

For a **v2 head**, `mean_cost` is computed at load time from the token measurements and the
CURRENT price sheet: `mean_cost[i] = mean_in_tokens[i]·price_in[i] + mean_out_tokens[i]·price_out[i]`.
That split is deliberate: how many tokens a query averages is a *measurement*, frozen with
the head, but what those tokens cost is a *market fact* that moves — so
`scripts/refresh_prices.py` keeps the routing trade-off itself honest. A v1 head bakes the
whole `mean_cost` in, which freezes fit-time prices into every routing decision; it still
works; the server banner says which format it loaded.

`context` declares what transcript distribution the head was fit on. The router feeds
conversation history into the forward pass **only** for a `"multiturn"` head; a
`"standalone"` head (the shipped one) routes on the latest user turn alone, because hidden
states from a distribution the head never saw make it route worse, silently.

(For a research head or a subnet head of protocol 3 or 4, whose scores are odds. A protocol
5 subnet head's scores are not chances, so its `lam` is just the price weight its miner chose
for its picks: docs/FOLLOWING_THE_CHAMPION.md, "Protocol 5".) `lam` converts dollars into
probability points: at `lam=1.0`, a model must be 1 percentage
point likelier to be right to justify one extra cent per query. Override it at runtime with
`--router-lambda`, `FUGAL_LAMBDA`, or `Fugal(router_lambda=...)` — that changes the decision
rule, never the stored head.

Inspect the shipped one:

```bash
python - <<'PY'
import numpy as np
z = np.load("data/router_head.npz")
for k in z.files:
    print(f"{k:10} {str(z[k].shape):12} {z[k].dtype}")
print(float(z["lam"]), [str(m) for m in z["models"]][:3])
PY
```

## Subsetting is free and exact

Every row of `W` is a separate logistic regression. Nothing is normalised across models — no
softmax, no shared denominator — so removing rows cannot change the scores of the rows that
remain:

```bash
python -m fugal --models "openai/gpt-5.5,deepseek/deepseek-v4-pro" --route "..."
FUGAL_MODELS="openai/gpt-5.5,deepseek/deepseek-v4-pro" python -m fugal --serve
```

The `p_solve` printed for a model in a two-model pool is the same one it gets in the full
seventeen, and the ranking among the survivors is unchanged. Use this when you hold keys for
some providers and not others. Fugal validates the list against `models` and refuses unknown
ids rather than silently ignoring them.

One caveat, so nobody is surprised by it: the two scores can differ in the final bit
(~1e-16). BLAS picks a different blocking for a `(17, 1024)` matrix-vector product than for a
`(2, 1024)` one, so the same dot product accumulates in a different order. That is arithmetic,
not the models influencing each other — it is thirteen orders of magnitude below the smallest
utility gap in the shipped head, and `verify/verify_head.py` asserts both the bound and the
rank stability over 200 random subsets.

## Adding a model is a different thing entirely

You cannot append a row. A row of `W` is what was learned from that model's measured
performance across a large set of questions; there is no way to derive it from the model's
name, its price, or the other rows. Nothing in this repo can produce one, and inventing one
would produce confident routing that means nothing.

What it actually takes:

1. Run the candidate model over the same question set the existing head was fit on, and grade
   each answer. That grading is the expensive part and the part that has to be trustworthy.
2. Fit a logistic head on `(hidden_state(question) -> solved?)` for that model, using hidden
   states from the **same backbone under the same `ROUTER_SYSTEM_PROMPT`** (see the warning
   below).
3. Append the row to `W`, its bias to `b`, its id to `models`, and its measured mean token
   counts to `mean_in_tokens` / `mean_out_tokens` (v2; for a v1 head, its measured mean cost
   to `mean_cost`). Save with the same keys, and make sure the model has a row in the price
   sheet — an unpriced model is refused at startup.

Point `FUGAL_HEAD` at your `.npz` to serve it. That work lives in the research repository, not
here.

`backbone_revision` is what `scripts/fetch_backbone.py` downloads when the head declares
it, so a head can bring its own backbone pin. `provenance` is printed by the server banner
so a routing-quality report can say which head it was. Both are read with pickle disabled,
like every other array: a head from a source you do not control cannot run code on load.

## Shipping a new head

**A subnet champion head does not use this procedure**: it is landed by one verified command,
`scripts/land_head.py`, and served from outside the repo. See
[LANDING_A_SUBNET_HEAD.md](LANDING_A_SUBNET_HEAD.md). What follows is for a research head
fitted in the legacy format.

Heads are trained outside this repo, and this is the procedure for landing one here. Every step is mechanical except the last, which is the only one that tells you whether
the head is any good.

1. **Save it in the v2 format** with `context`, `backbone_revision` and `provenance` set. A
   v1 head works, but freezes fit-time prices into every routing decision until replaced.
2. **Drop it in** as `data/router_head.npz` (or point `FUGAL_HEAD` at it to try first).
3. **Re-sync the price sheet**: `python scripts/refresh_prices.py`. The sheet must cover
   every model the head scores or the server refuses to start; the model list is taken
   from the head, so a head that adds or drops a model rewrites the sheet accordingly.
4. **Check the artifact**: `python verify/verify_head.py` (CI runs this on every push, and
   fails on a head the sheet does not cover).
5. **Check the backbone pin**: if `backbone_revision` changed, `python
   scripts/fetch_backbone.py` again — the CI cache key includes it.
6. **Measure it**: `python verify/verify_calibration.py --fixture <held-out graded rows>`
   and put the end-to-end table in the PR. The subnet grades model×question outcomes, so a
   held-out fixture (`docs/EVALUATION.md`) is a by-product of training, not extra work.
   Every documented example table (README, `docs/INTEGRATION.md`) must be regenerated
   from real runs of the new head; `CONTRIBUTING.md` says why.

For heads published more often than this repo releases, publish the `.npz` as a versioned
release asset and point `FUGAL_HEAD` at it. Rolling back is pointing at the previous one.

## Two ways to silently break it

**The head and the backbone travel together.** These weights were fit on hidden states from an
unmodified `Qwen/Qwen3-0.6B` at one HuggingFace revision, which `scripts/fetch_backbone.py`
pins. Serve them on a different revision or a fine-tuned backbone and nothing crashes — the
router just routes worse, which is the worst failure mode available.

**The prompt is part of the artifact.** The hidden state is taken with
`ROUTER_SYSTEM_PROMPT` as the system message and the question as the user message, formatted
as raw `role: content` lines rather than a chat template, and mean-pooled across all input
tokens. All of that was fixed when the head was fit. Editing the prompt or pooling strategy
in `router.py` invalidates the head without any visible error.

## How these constants were chosen

The router prompt, mean-pooling strategy, and transcript format were selected via a systematic
ablation (4 positions x 4 prompts = 16 combinations, 10 seeds x 4-fold CV each). Mean-pooling
outperformed all single-token positions (including the penultimate-token position used in prior
work), and the clean routing prompt was statistically indistinguishable from alternatives
(p > 0.20). The ablation data is in the research repository.

If you fit your own head, use the same prompt and pooling strategy, or rerun the ablation
under your setup.

## Future direction

Per-model mean token counts are still a per-model *constant* — a one-line question and a
"write me 3,000 lines" request pay the same routing cost penalty. The theoretically right
quantity is `E[cost | query, model]`; the input half is already known at routing time (the
query's own token count), and the output half could become a per-query prediction. Both are
head-format extensions: when they land they will be new declared arrays here, not code
changes.

## Two profiles: the research head and subnet heads

Core serves two kinds of head. Which one a file is, is read from the file; nothing is guessed
from its name, size or model count.

| | **research head** (the July head, shipped) | **subnet head** (SN70 miners) |
|---|---|---|
| detected by | no `contract` member | `contract = "fugal-success-v1"` |
| format | v1 (`mean_cost`) or v2 (token means), above | strict, see [SUCCESS_CONTRACT.md](SUCCESS_CONTRACT.md) |
| embedding | `system: …
user: …` raw lines, mean pool, L2, **no length limit** | same text, **2048-token right truncation**, attention-mask mean, L2 (`profile_id` pins all of it) |
| models | the 17 of `data/models_2026-06.json` | the protocol's menu: v1 = the same 17, **v2 = 19 different ones** |
| routing prices (default) | `data/models_2026-06.json` (refreshable) | the protocol's **pinned** table, `data/subnet/models_v{1,2}.json` |
| decision | `argmax(p − λ·cost)` | `rank(p, cost, λ)`: utilities on a 1e-4 grid, first max in row order |
| `/health` `router.source` | `"research"` | `"subnet"` |

The July head keeps working byte for byte: same loader branch, same sheet, same arithmetic
(`tests/test_subnet_head.py::JulyHeadUnchanged`). Below 2048 tokens the two embeddings take the
same text; they still are **not interchangeable**, because each head was fit on its own.

### Which subnet protocol: `cost_profile_id`

A subnet head carries `cost_profile_id`, the digest of the token manifest its `mean_in_tokens`
/ `mean_out_tokens` were copied from. That names the protocol:

| protocol | token manifest | price table | `cost_profile_id` |
|---|---|---|---|
| v1 | `data/subnet/benchmark_tokens_v1.json` | `data/subnet/models_v1.json` | `e8180f7c49d5…` |
| v2 | `data/subnet/benchmark_tokens_v2.json` | `data/subnet/models_v2.json` | `be049f285246…` |
| v3 menu A | `data/subnet/benchmark_tokens_v3.json` | `data/subnet/models_v3.json` (served from `models_v3b.json`, a superset) | digest of the manifest |
| v3 menu B | `data/subnet/benchmark_tokens_v3b.json` | `data/subnet/models_v3b.json` | digest of the manifest |

A protocol v4 head (unreleased) has no row in this table: it need carry no token means and
no `cost_profile_id`, and is priced and called from the epoch's published menu, which is
served beside it (`FUGAL_MENU`). See [SUBNET_HEADS.md](SUBNET_HEADS.md), "Protocol v4".

These files are **verbatim copies** of fugal-subnet's consensus files (commit and sha256
in `data/subnet/SOURCE.json`); `fugal/subnet.py` checks every hash at load and refuses an
edited file. Never refresh, reformat or re-price them: they are what the head was scored
under. A head naming any other manifest (a superseded one, a synthetic test head) is
refused unless `FUGAL_PRICES` names a sheet explicitly.

### The decision rule a subnet head implies, and where serving differs

The subnet's TEE harness routes each question with
`rank(predictions(W, b, h), cost, λ=1.0)[0]`, where `cost[i] = mean_in_tokens[i]·in[i] +
mean_out_tokens[i]·out[i]` at the pinned prices (`fugal_subnet/tee/harness.py`,
`routing_protocol.benchmark_costs_for`). Core with no overrides computes exactly that, and
`verify/verify_subnet_parity.py` proves it question by question against published reveals.

Serving differs from the benchmark only where an operator chooses, or where the product must:

| | subnet benchmark | core serving | effect |
|---|---|---|---|
| prices | pinned table | pinned table by default; `FUGAL_PRICES` can point at live prices | live prices can change picks |
| λ | always 1.0 | head's `lam` (1.0; `land_head.py` refuses anything else); `FUGAL_LAMBDA` overrides | changes picks |
| pool | full menu | `FUGAL_MODELS` subset allowed (exact for the rows kept) | changes picks |
| embedding batch | 2 (miner) | 1 (one request at a time) | float noise ~1e-6, absorbed by the 1e-4 grid; parity measures it |
| worker call | benchmark prompt, `max_tokens` 16384, each model's pinned `reasoning` | house `WORKER_SYSTEM_PROMPT`, caller's `max_tokens` (≤ 32000 for the pinned sheet, which has no `max_out`), **no `reasoning` field** | not a routing difference, but `p_solve` was measured under the benchmark settings |
| billing | table estimate | what OpenRouter charged | none on routing |

All 19 v2 model ids were present in OpenRouter's public listing on 2026-11-11; six had drifted
from the pinned prices (deepseek-v4-pro-0813, glm-5.3, qwen3.8-27b, deepseek-v4.1-flash,
minimax-m3.1-flash, glm-5.3-flash). That drift changes what a call *costs*, which billing
already counts, not what the router *picks* under the pinned table.

Landing one: [LANDING_A_SUBNET_HEAD.md](LANDING_A_SUBNET_HEAD.md).

New `fugal-success-v1` heads have a distinct, strictly validated artifact and
embedding profile. See [SUCCESS_CONTRACT.md](SUCCESS_CONTRACT.md). Existing v1/v2
heads keep the behavior documented above; they are never reinterpreted.

## Subnet heads

Heads trained on the Fugal subnet are success heads whose rows are the subnet's menu
entries. See [SUBNET_HEADS.md](SUBNET_HEADS.md).

## The input cap and a pinned backbone profile (2026-12-16)

**Where a head records what it reads.** For a research head, the `context` field says which
transcripts it was fit on (`standalone` or `multiturn`), and it reads the whole text: no cap.
For a success-contract head (subnet heads, and Fugal's own launch router), the head's input
context is its **profile**, named in the head by `profile_id` (the sha256 of the profile's
canonical JSON): backbone and revision, system prompt, transcript format, `max_length` (the
input cap, in tokens of `system: {system_prompt}\nuser: {question}`), `truncation_side`
(`right`: the first tokens are kept), padding and pooling. Training and serving use the same
rule (`success_contract.tokenize`, or `backbone_profile.tokenize` for a pinned profile), so a
served pick is the offline pick. The stock profile's cap is 2,048 tokens.

**`FUGAL_ROUTER_MAX_INPUT_TOKENS`** states the cap the operator expects. A head whose
recorded cap differs, or a research head (which records none), is refused at load. Unset: no
check. `/health` `router.input_cap_tokens` says what the served head reads (null for a
research head), and `router.backbone` which backbone.

**`FUGAL_BACKBONE_PROFILE`** names a profile file (`fugal-backbone-profile/1`: the exact
profile dict and the sha256 of every backbone file) for a head fit on another backbone. Only
`version`, `model`, the revisions, `system_prompt` and `max_length` may differ from the
stock profile; everything else is fixed by the code and checked. A format-2 head whose
`profile_id` and `backbone_revision` are that profile's is then served with it: `FUGAL_MODEL`
names the backbone directory, every file is checked byte for byte, and it loads with
`AutoModel` as the head's embeddings were made. Stock-profile heads are served exactly as
before. `data/profiles/launch-q35_08b-2048-v1.json` is the launch router's (Qwen3.5-0.8B at
`2fc06364715b967f1860aea9cf38778875588b17`, cap 2,048, right truncation; profile_id
`75b6b74e…`). Code and rules: `fugal/backbone_profile.py`.

## The compute dtype (2026-12-17)

**`FUGAL_ROUTER_COMPUTE_DTYPE`** = `float32` (unset, the default) or `bfloat16`. With
`bfloat16` the backbone's weights and matmuls run in bfloat16 on the CPU (Intel AMX does them
in hardware on Sapphire Rapids, e.g. GCP c3); the mean pool, the L2 norm and the head stay
float32. The profile is not changed by it: every head is fit on float32 embeddings, and a
profile still says `"dtype": "float32"`. So bfloat16 is a serving setting that must be earned
per head and per backbone: its picks must equal the float32 picks on at least 99% of the
head's held-out questions (measured, with the accuracy change reported), or the operator
serves float32. Anything else is refused at load. `/health` `router.compute` says what ran:
`dtype`, the CPU's `amx_bf16` / `amx_tile` / `avx512_bf16` / `avx512f` flags, torch's CPU
capability and its thread count. Code: `fugal/backbone_profile.py` (`compute_dtype`,
`compute_facts`), `fugal/router.py` (`FugalRouter`).
