# Fugal

[![CI](https://github.com/fugal-ai/fugal-core/actions/workflows/ci.yml/badge.svg)](https://github.com/fugal-ai/fugal-core/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**One forward pass picks the model. Then it calls that one model, once.**

A small frozen model reads your question and a trained linear head predicts, for each model
on a menu, how likely that model is to answer it correctly. Discount those scores by price,
take the best one, call it. The router generates nothing and never asks a second model to
check the first: a routing decision costs one forward pass on a CPU core and zero API credit.

```python
h = hidden_state(question)          # one forward pass of the frozen backbone, on CPU
p = sigmoid(W @ h + b)              # score for each model on the head's menu
utility = p - lam * cost            # discounted by price
worker = argmax(utility)            # call this one, once
```

This repository is that router: the library, the CLI, an OpenAI- and Anthropic-compatible
server, and the tooling that reads, verifies and serves heads trained on the
[Fugal subnet](https://github.com/fugal-ai/fugal-subnet) (Bittensor SN70).
It is also what the [Fugal gateway](https://github.com/fugal-ai/gateway) imports to route.

## What is not here

**No trained head ships in this repository.** The router needs a head (`.npz`, contract in
[`docs/HEAD_FORMAT.md`](docs/HEAD_FORMAT.md)) and a pinned backbone checkout, and this
repository provides neither:

- Heads are data, not code. The head that Fugal's own deployment serves is identified by its
  sha256 (the gateway publishes that hash for verification), and the project keeps its trained
  heads private for now. Heads trained by subnet miners carry the miners' terms, and the
  follower fetches them by hash from the subnet's public store; see
  [`docs/FOLLOWING_THE_CHAMPION.md`](docs/FOLLOWING_THE_CHAMPION.md).
- Bring your own: train one to the format, or land a subnet head with `scripts/land_head.py`
  ([`docs/LANDING_A_SUBNET_HEAD.md`](docs/LANDING_A_SUBNET_HEAD.md)), then point `FUGAL_HEAD`
  at it. The default path `data/router_head.npz` is where a head placed by hand is found.
- The backbone is fetched, never committed: `python scripts/fetch_backbone.py`
  (pinned revision, hashes checked at load).
- Benchmark questions, labels and graded evaluation sets are not included either.
  `docs/EVALUATION.md` says what a fixture must look like if you have your own.

Without a head the unit tests below still run (they use synthetic heads), but `--route`,
`--query` and `--serve` stop with "router head missing".

## Try it

```bash
pip install -e .                            # adds a `fugal` command; python -m fugal works too
python scripts/fetch_backbone.py            # one-time: the pinned backbone -> artifacts/
export FUGAL_HEAD=/path/to/your-head.npz    # a head you trained or landed
python -m fugal --route "what is 15% of 240?"    # $0: local forward pass, no key, no call
```

(The router never needs a GPU. On Linux, `pip install torch --index-url
https://download.pytorch.org/whl/cpu` *before* `pip install -e .` keeps you on the CPU wheel.)

`--route` prints the table of models with their scores, cost and utility, and marks the one
it would call. Bare `python -m fugal --route` opens an interactive inspector. Still $0.

`FUGAL_MODELS="a,b,c"` (or `--models`) restricts the pool to models you hold keys for.
Subsetting is exact for a linear head: each row of `W` is an independent logistic head, so
dropping rows cannot disturb the ones that remain. (`verify/verify_head.py` checks this over
random subsets.) The reverse does not hold: you cannot add a model the head was never fit on.

## Actually answer the question

This is the part that spends money. Set an OpenRouter key first:

```bash
export FUGAL_API_KEY=sk-or-...
python -m fugal --query "what is 15% of 240?"
```

It prints the routing decision, calls that one model, and prints the answer with what it cost.

## Serve it to your existing tools

```bash
python -m fugal --serve --port 8090 --spend-cap 5.00
```

One process, two wire shapes: `POST /v1/chat/completions` (OpenAI) and `POST /v1/messages`
(Anthropic), both with streaming and tool calling, plus `POST /v1/route` which is always $0
and needs no key. [`docs/INTEGRATION.md`](docs/INTEGRATION.md) has the configuration for
Claude Code, OpenClaw and SDKs, and an honest list of what does not work.

**Always pass `--spend-cap`.** It is a cumulative USD ceiling; past it the server returns
402 instead of spending. It is checked before each call, so concurrent requests can overshoot
slightly, and it resets on restart: a brake, not an accounting record. Set a hard limit on
the OpenRouter key too; that is the only one that survives a bug in this code.

Browsers are locked out by default: no CORS headers unless you name an origin with
`--cors-origin`, and on a loopback bind the `Host` header must name loopback. Otherwise any
page you happened to be visiting could spend your credit from your own machine. See
[`SECURITY.md`](SECURITY.md).

## Layout

```
fugal/router.py          the model: backbone -> hidden state -> head -> one worker call
fugal/serve.py           the wire-shape adapters, the HTTP server (build_app) and the CLI
fugal/subnet*.py, menu_v4.py, head_v2.py, reveal_v5.py, success_contract.py,
  backbone_profile.py    reading and verifying heads trained on the subnet (protocols 3 to 5)
data/models_2026-06.json price sheet, USD per million tokens, plus max output tokens
data/subnet/             verbatim, hash-pinned copies of the subnet's routing tables (MIT)
data/profiles/           a pinned backbone profile (file hashes, prompt, pooling)
docs/HEAD_FORMAT.md      the .npz contract, and the limits of subsetting
docs/INTEGRATION.md      wiring Fugal into Claude Code / OpenClaw / SDKs
docs/EVALUATION.md       how to check a head is any good, and what that needs
docs/LANDING_A_SUBNET_HEAD.md, FOLLOWING_THE_CHAMPION.md   landing and following subnet heads
verify/                  head properties, the one-call promise, calibration, subnet parity
scripts/                 fetch_backbone, land_head, follow_champion, refresh_prices, fixture makers
tests/                   adapters, decision rule, server, subnet protocols (synthetic fixtures)
```

Checkable on a fresh clone, no backbone and no network:

```bash
python -m unittest discover -s tests
ruff check .
```

Some tests skip on a public checkout because they read the withheld head, or a subnet
checkout (`FUGAL_SUBNET_DIR`) that is not present. They name why when they skip.

## What this does not claim

- A head declares what it was fit on (`context`, backbone revision, system prompt, pooling),
  and the router reads only the latest *user* turn for a `"standalone"` head: never a tool
  result, never history, because hidden states from a distribution the head never saw make it
  route worse, silently. See `docs/HEAD_FORMAT.md`.
- `ROUTER_SYSTEM_PROMPT` and mean-pooling are part of a trained artifact. Changing either
  silently invalidates every head fit under them.
- Billing does not depend on the price sheet: `meta.cost`, `X-Fugal-Cost-USD` and the spend
  caps count what OpenRouter reports it charged for each call, and fall back to the sheet only
  when a response carries no charge (`cost_source` says which). The sheet drives the free
  `--route` / `/v1/route` cost estimates; `python scripts/refresh_prices.py --check` reports
  drift.
- Nothing here proves a head's scores are *calibrated*, only that a head is well-formed
  (`verify/verify_head.py`) and that exactly one model is called (`verify/verify_routing.py`).
  `docs/EVALUATION.md` specifies a held-out fixture format for the rest.

## Security

Report vulnerabilities privately; see [`SECURITY.md`](SECURITY.md).

## License

Apache-2.0 (see `LICENSE`). The hidden-state extraction path derives from Apache-2.0 work
credited in `NOTICE`. `data/subnet/` is MIT, from fugal-subnet (`data/subnet/LICENSE`). The
backbone (Qwen3-0.6B, Apache-2.0) is fetched at setup time and never redistributed here.
