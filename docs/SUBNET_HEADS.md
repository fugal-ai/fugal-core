# Serving a head trained on the Fugal subnet

The Fugal subnet (Bittensor SN70) pays miners to train router heads; the best one holds the
seat. This page is how fugal-core serves such a head, and how to switch a deployment to the
current champion.

## What a subnet head is

A subnet head is a `fugal-success-v1` head ([SUCCESS_CONTRACT.md](SUCCESS_CONTRACT.md)):
independent per-row logistic odds over the pinned Qwen3-0.6B embedding. What its rows mean is
declared inside the file, by its `cost_profile_id` — the identity of the token manifest it was
fit against. Each subnet protocol pins one manifest, so fugal-core recognises the protocol
without being told (`fugal/subnet_menu.py`, `head_protocol`):

| Protocol | Rows are | Called with |
| --- | --- | --- |
| v3 (from 2026-11-17, subnet v0.5.0) | **menu entries**: a model at a reasoning effort, e.g. `openai/gpt-6.1-sol@high` (53 entries) | the entry's own `model`, `reasoning`, `max_tokens` (up to ~128k) and pinned OpenRouter `provider` order with no fallbacks |
| v2 | model ids | the model's pinned `reasoning`, 16,384-token budget |
| v4 (unreleased) | **entries of the epoch's published menu**, by id | the entry's own request fields, read from that menu (below, "Protocol v4") |

The subnet scored the head's odds on exactly those calls, so fugal-core sends exactly those
request fields (`subnet_menu.request_for`, byte for byte the subnet's
`routing_protocol.request_for`), with the same system prompt (`WORKER_SYSTEM_PROMPT` is the
subnet's pinned v3 prompt). The menu, the token manifests, the prompt and the odds code
(`fugal/head_odds.py`) are vendored verbatim from one subnet commit; `data/subnet/SOURCE.json`
names it and pins every hash, and `tests/test_v3_heads.py` checks them against a subnet
checkout when one is present.

## How a request is routed

1. Embed the latest user turn with the pinned success profile (history is not used: subnet
   heads are fit on standalone questions).
2. Odds per entry: `p = sigmoid(W·h + b)`. The odds the subnet's validators score are the
   same numbers rounded to 1/10,000 (`head_odds.odds`); `/v1/route` and the response's
   `fugal` block report those (`odds`, `scores_are_odds: true`) for protocols 3 and 4, which
   scored them as chances. A protocol 5 head is scored on its real picks only, so its numbers
   are reported as scores (`scores_are_odds: false`, `odds: null`): they order the entries.
3. Cost per entry: the subnet's pinned price × the manifest's mean tokens for that entry.
4. Pick the first maximum of `p − λ·cost` on the 1e-4 grid (the shared selector). λ is the
   price dial: `--router-lambda` / `FUGAL_LAMBDA`, default the head's own (the subnet scores
   at λ=1). Higher λ trades down to cheaper entries on easy questions.
5. Call that entry once, with its pinned request fields. A caller's smaller `max_tokens` is
   honoured; a larger one never raises the entry's own budget. The client timeout is the
   subnet's deadline for the entry's effort: 10 min at low, 15 at medium or none, 30 at
   high/xhigh/max.

Responses name both the routed entry (`final_model`, e.g. `openai/gpt-6.1-sol@high`) and the
model actually called (`worker_model`, `openai/gpt-6.1-sol`). Costs use OpenRouter's reported
charge when present, else the subnet's pinned price for the entry.

## Switching a deployment to the champion's head

Once the root validator publishes verified heads to the reveal bucket, a timer running
`scripts/follow_champion.py` does all of this automatically, with every check
`land_head.py` runs: [FOLLOWING_THE_CHAMPION.md](FOLLOWING_THE_CHAMPION.md). By hand:

The current champion is in the root validator's newest reveal; its head is stored by the
head's sha256.

1. Find the champion's head hash: the newest public reveal,
   `https://storage.googleapis.com/fugal-reveals/70/<epoch>/reveal.json`, field
   `v2_state.seat.champion` (the full sha256; reveals are public).
2. Get the head file by that hash (the follower fetches it from the public store; see
   FOLLOWING_THE_CHAMPION.md), put it on the host that serves, and check `sha256sum` equals
   the hash. Do not republish a head without its miner's agreement.
3. On the host, check the head loads and routes, for free (no worker call):
   `FUGAL_HEAD=/opt/fugal/heads/<sha256>.npz python -m fugal --route "what is 15% of 240?"`
   The table must show menu entries such as `…@high` and the banner `fugal-success-v1`.
   The backbone must be the pinned Qwen3-0.6B (`python scripts/fetch_backbone.py`).
4. Point the service at it: set `FUGAL_HEAD=/opt/fugal/heads/<sha256>.npz` in the service's
   environment (systemd drop-in or env file), restart, and confirm with `POST /v1/route`:
   `"protocol": 3, "scores_are_odds": true`.
5. Roll back by restoring the previous `FUGAL_HEAD` and restarting.

**Embedding this router in your own service.** `fugal.router` can make the PICK only, with
the worker call made by your code. For a v3 head, that code must send
`Fugal.worker_request(entry, max_tokens)` (and `worker_timeout`, `worker_temperature`, this
repo's `compose_system`) instead of calling the entry id as a model:
`openai/gpt-6.1-sol@high` is not an OpenRouter model slug. See
docs/LANDING_A_SUBNET_HEAD.md step 5.

`FUGAL_PRICES` set by an operator wins, as for every head (`prices_path_for`); unset, a v3
head is priced and called from `data/subnet/models_v3b.json`. `FUGAL_PRICES`, `FUGAL_LAMBDA`
and `FUGAL_MODELS` each change picks away from the ones the head was scored on, so an embedding
service should refuse them.

## Menu B (fugal-subnet v0.6.0)

From finney block 9,531,000 the subnet's v3 menu is menu B: menu A's 53 entries unchanged plus
`openai/gpt-6.2-astra@low/high/max` and `openai/gpt-6.2-sol@low/medium/high/max`. A head built
for menu B (60 rows) declares menu B's token manifest as its cost profile; a menu A head (53
rows) declares menu A's. Both are protocol 3 and both are served from menu B's table, which
is row for row identical to menu A's on menu A's entries (tests/test_v3_heads.py::TestMenuB).

## Protocol v4 (unreleased): heads on the published menu

From subnet protocol v4 the menu is no longer a vendored table. It is published state that
can change between epochs: each epoch runs on a `MenuState`, named by the sha256 of its
canonical JSON, whose bytes the root publishes at
`https://storage.googleapis.com/fugal-reveals/70/menus/<menu hash>.json`; each v4 reveal
names the menu its epoch ran on, and the published menu it was carried from, in
`menu: {"epoch": "e…", "hash": "<menu hash>", "source": {"epoch": "e…", "hash": "<hash>"}}`.

A v4 head is today's success-contract artifact with three differences
([SUCCESS_CONTRACT.md](SUCCESS_CONTRACT.md), "Protocol v4 heads"): its rows are keyed by
menu entry id, it need carry no token means and no `cost_profile_id` (they are never read),
and it may carry up to 72 rows (W and b little-endian float32 or float64). So a v4 head cannot
say which protocol it is: **a menu makes it v4.** Serve it with its menu, `FUGAL_HEAD=<head> FUGAL_MENU=<menu file>`, or through the
pointer `scripts/follow_champion.py` keeps (`FUGAL_HEAD_POINTER`,
[FOLLOWING_THE_CHAMPION.md](FOLLOWING_THE_CHAMPION.md)). A v4-only head with no menu is
refused at start, never served from a price sheet.

On that menu (`fugal/menu_v4.py`):

- **Entries** are the menu's FULL entries, in its order (sorted by id). A provisional entry
  (a proposal that joined and that the gates have not decided: `scored_from` 2^53 - 1, with a
  record in `provisional`) is never picked, by the validators' picks for the seat holder or
  here. A head row for an id not on the menu, or for a provisional entry, is never read; an
  entry with no row is never picked. A head with no row for a full entry is refused.
- **Odds** are the v3 odds, `head_odds.odds` (exact integers on the 1/10,000 grid).
- **Cost** is the entry's pick cost from the menu: `(price_in x pick.mean_in + price_out x
  pick.mean_out) / 10^15` dollars, exactly (prices in picodollars per token, means in
  milli-tokens; an entry without a `pick` table is priced at its call means `mean_in` /
  `mean_out`). Never from the head.
- **The pick** is the first maximum of `odds / 10,000 - lambda x cost`, every term an exact
  fraction, ties to the first entry in the menu's order, lambda = the benchmark lambda 1
  (the head's `lam` is not read; `FUGAL_LAMBDA` still overrides, and changes picks).
- **The call** is the entry's own request fields and nothing else: `model`, `reasoning`,
  `max_tokens` and `provider: {order, allow_fallbacks: false}` (the subnet's
  `menu_state.request_for`). Billing falls back to the menu's prices.

The menu is read strictly: at most 1 MiB, its sha256 must be the name it was asked for, the
bytes must be the canonical encoding (sorted keys, no whitespace, ASCII, no fractional
number, no repeated key), and every field the product reads is type- and range-checked.
Fields it does not read (retired records, allowlists, cooldowns, per-category pick costs,
measured rates, …) are not interpreted, so the format can gain fields; the hash still binds
them. Menus are cached by hash. Most epochs run on a *carried* menu (the previous state with
only `epoch` changed): it is rebuilt from the source the reveal names (its bytes must be the
menu of the source epoch), set to the reveal's epoch and checked against `hash`
(`MenuStore.for_reveal`, the subnet's `menu_publish.menu_from_field`).

The pick is re-implemented, not vendored: the subnet's `picks_v4.challenge_picks` (its
`head_odds.picks_and_odds_v4` over the full entries) takes its `MenuState` and
`HeadArtifact`, so a verbatim copy cannot run here. Equality is shown on fixtures the
subnet's own functions produced (`scripts/make_v4_fixtures.py`, pinned to a subnet commit in
`tests/fixtures/v4/SOURCE.json`): 1,360 embeddings over eight menus (provisional entries,
one made full, retired entries, repriced, tied) and sixteen float32/float64 heads, every
pick, every odds cell and every published holder-pick document (`tests/test_v4_menu.py`),
and on reveals the subnet's offline rehearsal wrote: all 6,000 published holder picks
(`tests/test_v4_landing.py`). Re-run the script after the subnet changes a file listed in
its `PINNED`.

The seat holder answers no scored question, so a v4 reveal has no routing decisions for it.
Every validator computes its picks on the epoch's challenge list and the reveal publishes
them: `picks_v4.list` (`[question id, category]`) and `picks_v4.holder_picks`
(`{"head": <sha256>, "picks": <base64>}`, one little-endian int8 per list question, an index
into `models`, -1 for none). Parity is checked against those, on every list question whose
prompt the reveal carries (the scored slice).

Landing a v4 head: `scripts/land_head.py --protocol 4` (it rebuilds each scoring reveal's
menu and proves parity on it), or let `scripts/follow_champion.py` do it.

## Updating the vendored subnet files

When the subnet releases a new menu (monthly) or prompt: copy every file listed in
`data/subnet/SOURCE.json` from one subnet commit, update the hashes and commit id there and,
if the prompt changed, `subnet_menu.SYSTEM_PROMPT_V3` and its hash. A head fit for a menu the
product does not carry is not recognised as a subnet head and falls back to the product price
sheet, where its entry ids are unpriced, so it refuses to load rather than route wrongly.
