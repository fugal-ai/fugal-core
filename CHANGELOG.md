# Changelog

Notable changes to Fugal. Format loosely follows [Keep a Changelog](https://keepachangelog.com/);
versions are [semantic](https://semver.org/), where the public surface is the CLI, the HTTP
endpoints, the `Fugal` class, and the `.npz` head contract in `docs/HEAD_FORMAT.md`.

**A note on what a version number does not cover.** The router head is data, not code.
Replacing `data/router_head.npz` changes every routing decision without changing any
version here. Head changes are called out explicitly under their release.

**About this public tree.** It is a single-commit snapshot of the project's code and was
first published on 2026-12-16 without its history and without any trained head. Entries below
that mention "the shipped head" refer to the v1 research head (`data/router_head.npz`), which
is not included.

## [Unreleased]

- **bfloat16 backbone, opt-in (`FUGAL_ROUTER_COMPUTE_DTYPE=bfloat16`).** A success head's
  backbone (stock or pinned profile) may run in bfloat16 on the CPU, for Intel AMX; pooling,
  norm and head stay float32, the profile and head identity are unchanged. Default float32,
  as before. `/health` `router.compute` reports the dtype and the CPU's bf16 flags. Gate and
  rules: `docs/HEAD_FORMAT.md`, "The compute dtype".

- **Head format 2 (subnet v0.12.0).** A protocol v5 head may carry one hidden layer (`W1`
  (H <= 64, 1024), `b1`, `W2` (rows, H), `b2`, `head_format` = 2) in place of `W, b`.
  `fugal/head_v2.py` reads it with the validators' acceptance (fields, dtypes, bounds, each
  row of W1 and W2 within the row-norm cap 3) and evaluates it exactly as they do (exact
  products, `math.fsum`, binary32 rounding of each unit, ReLU, the pinned threshold table),
  so its odds and picks are the subnet's integer for integer. `router.load_head_v4`,
  `menu_v4.picks_and_odds` / `ranked` (`mlp=`), `subnet.run_parity_v5`, `land_head.py` and
  so `follow_champion.py` serve, prove and land a format-2 champion; protocol 4 still reads
  linear heads only, and linear heads are read and routed exactly as before. A `heads_v5`
  row's sixth field (2) is read. Parity: `tests/test_head_v2.py` against fixtures made by
  the subnet's own code (`scripts/make_head_v2_fixtures.py`), regenerated from a local
  checkout when present; `verify/verify_subnet_parity.py --synthetic-v2 [--subnet DIR]`.
  The success contract is unchanged (the subnet's vendored copy did not change).

- **The champion follower lands v5.1 seat holders again.** On finney it refused every new
  holder from 2026-12-04 (`parity FAILED` at 53/54 to 60/61, or "the menu does not price the
  entries as the reveal's exam_costs_v5"). Both were different inputs, measured on live data:
  from v5.1.1 an exam is picked on the NEXT epoch's menu (8 of 8 mispriced exams), and from
  v5.1 some exam questions are asked with remixed options whose text is not the pool's (16 of
  16 wrong picks). Parity now reads the exam's own menu (the next reveal's `menu` field) and
  the root's published exam embeddings (`<netuid>/emb/<exam epoch>.bin`, checked against the
  spec's `emb`): exact on every exam question (904 of 904 on e00026800-e00026811). This host's
  backbone is still checked on the questions it can embed: rows within the subnet's own
  agreement rule, picks equal except near-ties of at most 2 odds steps on the root's rows
  (justified by the measured noise, capped at 2% of those questions, logged and recorded).
  A refusal now exits 4 (NOT SWITCHING, an expected state; list it in the unit's
  `SuccessExitStatus`), parity inputs not published yet print `WAITING` (exit 0), and a
  served head that lags a published seat holder past `--lag-alert-hours` (default 3) prints
  one `LAGGING:` line and exits 5. An unknown protocol still exits 1.

- **A protocol 5 head's numbers are scores, not odds.** `scores_are_odds` is now true only for
  a research head and for subnet heads of protocols 3 and 4 (the protocols that decided the
  seat on the calibration of a head's odds); it is false for protocol 5 (scored on real picks
  only) and for any protocol this code does not know. For such a head the API reports
  `odds: null`, `/v1/route` adds a `rank` per row, `--route` prints a rank and a `score`
  column (no bar), and the verbose CLI and server log say `score=` instead of `p_solve=`.
  Picks and their order are unchanged. The `p_solve` field keeps its name for clients.

- **Follow the subnet's champion automatically.** `scripts/follow_champion.py`, run from a
  timer, reads the newest public reveal, and when the seat holder's head is not the one
  served, fetches it by hash from the public store (`heads/<netuid>/<sha256>.npz`), runs
  exactly `land_head.py`'s checks including parity against the reveals that scored it, writes
  a one-line rollback record and atomically switches a pointer file. It never switches to a
  head that fails a check, never restarts anything (it prints the command), and is safe to
  run often (a lock, bounded downloads and time, no partial files). The server serves the
  pointer's head when `FUGAL_HEAD_POINTER` names it and `FUGAL_HEAD` is unset. Works across
  the v3 to v4 switch. `--dry-run`, `--rollback`. See `docs/FOLLOWING_THE_CHAMPION.md`
  (with a systemd timer example).

- **Protocol v4 heads (subnet unreleased).** A head served with an epoch's published menu
  (`FUGAL_MENU`, or the pointer `FUGAL_HEAD_POINTER` names) is a protocol 4 head: rows keyed
  by entry id, priced from the menu's pick costs, routed with the subnet's exact v4 pick
  (exact odds, exact fractions, ties to the first entry in menu order) and called with the
  entry's own request fields only. `fugal/menu_v4.py` reads a menu by hash (size-bounded,
  hash-checked, canonical bytes only, only the fields serving needs), caches it and rebuilds
  carried menus. `success_contract.validate_head_v4` / `load_v4` accept a v4 head (token
  means and cost profile optional, up to 72 rows); `validate_head` is unchanged.
  `land_head.py --protocol 4` and `verify_subnet_parity.py` prove v4 parity on each reveal's
  own menu. Equality with the subnet's `picks_and_odds_v4` is shown on fixtures its own code
  produced (`scripts/make_v4_fixtures.py`, `tests/fixtures/v4/`). v1-v3 serving and landing
  are unchanged; `land_head.py` now writes its files atomically.

- **Protocol v4: the final formats (fugal-subnet v4/int).** A reveal's `menu` names its
  source (`{epoch, hash, source: {epoch, hash}}`): the epoch's menu is rebuilt from the
  source's published bytes (`MenuStore.for_reveal`). Provisional menu entries (`scored_from`
  2^53 - 1) are never picked, matching the seat holder's picks every validator publishes
  (`picks_v4.challenge_picks`). v4 parity is proved against those published holder picks
  (`picks_v4.holder_picks` over `picks_v4.list`), since the holder answers no scored question.
  v4 heads must carry little-endian float32 or float64 weights. Reveals are read up to 96 MiB.
  Fixtures are regenerated from v4/int, including reveals its offline rehearsal wrote; the
  served pick equals the published holder pick on all 6,000 of the rehearsal's.

- **`scripts/land_head.py` lands protocol v3 heads on both menus.** A head carrying the 7
  entries menu B added was refused as "not on the v3 menu" (the check read menu A only), and
  `--check-openrouter` refused every v3 head because it compared `model@effort` entries with
  OpenRouter's model ids. The menu check now reads the served table (menu B) and the
  OpenRouter check compares the model each entry calls, naming the affected entries.
- **The parity cache no longer needs a writable checkout.** `land_head.py`,
  `verify_subnet_parity.py` and `gate_c.py` default to `artifacts/parity_cache`, or to the
  user's cache directory (`$XDG_CACHE_HOME/fugal/parity_cache`) when the checkout cannot be
  written; `FUGAL_PARITY_CACHE` overrides both. A cache that cannot be written is reported
  and skipped instead of stopping the check.
- **Subnet heads land in one verified command.** `scripts/land_head.py` checks a SN70 head's
  sha256, strict artifact validity, embedding profile, backbone pin, protocol (from its
  `cost_profile_id`), token means, menu and λ, then proves parity: core's picks equal the
  reveal's `routing_decisions[uid]` on every scored question. It writes the head and a
  landing record to `artifacts/heads/` and never overwrites `data/router_head.npz` without
  `--install-default`. `verify/verify_subnet_parity.py` runs the same proof over any set of
  heads and reveals; `verify/gate_c.py` estimates, from published exploration data, whether a
  candidate beats the best single v2 model (`docs/EVALUATION.md`, "Gate C").
- **Pinned subnet tables** (`data/subnet/`, verbatim, hash-checked) and a head-aware default
  price sheet: a subnet head is served with its protocol's pinned table unless `FUGAL_PRICES`
  says otherwise. The July head is unchanged.
- **`GET /health` reports `router`**: which head is serving (source, sha256, profile, model
  count, backbone, and for a landed subnet head its epoch, uid and hotkey). No secrets, no spend.
- **Serving subnet heads (protocol v3).** A head trained on the Fugal subnet is recognised by
  its own cost profile (`fugal/subnet_menu.py`). From protocol v3 its rows are menu entries — a
  model at a reasoning effort, such as `openai/gpt-6.1-sol@high` — and each is called with the
  subnet's pinned request fields: model, reasoning effort, answer budget (up to ~128k tokens)
  and pinned OpenRouter providers with no fallbacks, in both the streaming and non-streaming
  paths. Entries are priced with the subnet's pinned prices; the client timeout follows the
  entry's effort (10–30 min). Responses and `/v1/route` report the routed entry, the model
  called, the subnet-identical odds and `scores_are_odds`. v2 subnet heads (pinned reasoning
  per model) and core heads keep working. See `docs/SUBNET_HEADS.md`.
- **House prompt = the subnet's v3 prompt.** `WORKER_SYSTEM_PROMPT` is now the subnet's pinned
  text: "Lead with the answer, then supporting detail" is gone (it made correct answers grade
  wrong), and a requested answer format now wins.
- **Menu B (fugal-subnet v0.6.0).** A v3 head built for menu B (60 entries: menu A's 53 plus
  `openai/gpt-6.2-astra@low/high/max` and `openai/gpt-6.2-sol@low/medium/high/max`) is
  recognised by its cost profile and served from menu B's table, a row-for-row superset of
  menu A's; 53-entry heads are unchanged. A v3 call sends no temperature (the subnet measured
  each entry at the provider default); v1/v2 heads still forward the caller's.
- Vendored from fugal-subnet `066c601` (v0.6.0): the v3 menus A and B, their token manifests
  and `fugal/head_odds.py`, hash-pinned in `data/subnet/SOURCE.json` next to the unchanged
  v1/v2 tables, and compared with the subnet by `tests/test_v3_heads.py`.

## [1.0.0] — 2026-09-08

Initial public release.

- **The router.** A 17-model logistic head over a mean-pooled, L2-normalised Qwen3-0.6B
  hidden state, and the price-discounted decision rule `utility = p - λ·mean_cost`
  (`docs/HEAD_FORMAT.md`). The shipped head is v1 (`mean_cost` baked in at fit time, λ=1.0); the
  v2 format (per-model token statistics, routing cost computed from the current price sheet
  at load) and a `context` declaration (`standalone` / `multiturn`) are supported. Subsetting
  with `--models` / `FUGAL_MODELS` is exact. The router reads the latest *user* turn — never
  a tool result, and history only when the head declares it was fit on it.
- **The server.** OpenAI Chat Completions and Anthropic Messages wire shapes from one
  process, with streaming and tool calling in both, exactly one worker call per turn, and a
  free `POST /v1/route`. Bearer auth (`FUGAL_SERVE_TOKEN`), a cumulative `--spend-cap`, an
  optional tokenless public tier bounded by `--daily-cap` and a per-IP rate limit, streamed
  spend settled even on client disconnect, and browser defences on by default: no CORS
  headers unless `--cors-origin` allows an origin, and a Host check on loopback binds
  against DNS rebinding. `SECURITY.md` has the threat model. The caller's `temperature` and
  `max_tokens` are passed through (the latter clamped to the model's real output limit);
  neither is invented when absent.
- **The CLI.** `--route` (free inspector, one-shot or interactive), `--query`, `--serve`,
  `--models`, `--router-lambda` / `FUGAL_LAMBDA`.
- **Verification.** Unit tests for the wire-shape adapters, the decision rule on a synthetic
  head, and the whole server through `build_app()` with a fake router (no backbone, <1s);
  `verify/verify_head.py` (head properties, pure numpy); `verify/verify_routing.py` (one call
  per turn against the real backbone, mocked worker); `verify/verify_calibration.py` (AUC,
  Brier, ECE and routed accuracy-vs-cost against baselines — needs a graded fixture,
  `docs/EVALUATION.md`).
- **Cost accounting.** Every cost figure and both spend caps count what OpenRouter reports
  it charged for the call (`usage.cost`); `data/models_2026-06.json` is the fallback and
  the source of the free routing-cost estimates (and routing input for a v2 head).
  `scripts/refresh_prices.py` re-syncs it with OpenRouter, `--check` reports drift without
  writing, and a weekly workflow fails loudly when prices move.
