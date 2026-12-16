# Following the champion: serve whatever head holds the subnet's seat

`scripts/follow_champion.py` replaces the hand steps of
[LANDING_A_SUBNET_HEAD.md](LANDING_A_SUBNET_HEAD.md) 1 to 3 for a deployment that should
always serve the subnet's current champion. Run it from a timer every few minutes. It never
restarts anything: it writes a small pointer file naming the head to serve, and a deployment
restarts the server when that file changes.

It needs a validator that publishes verified heads to the public reveal bucket
(fugal-subnet `fugal_subnet/head_publisher.py`): head bytes at
`heads/<netuid>/<sha256>.npz`, beside the reveals at `<netuid>/<epoch_id>/reveal.json`.
Until the root validator switches that on, every run ends "WAITING".

## What one run does

1. Lists `gs://<bucket>/<netuid>/e…/reveal.json` (public, no key) and reads the newest
   reveal, checked against the listing's size and MD5. Its `champion.champion` is the seat
   holder's head hash; `protocol_version` says how to land it (v3, or v4 with the menu the
   reveal ran on). Unknown top-level reveal fields are ignored.
2. Reads the pointer (`current.json`) to see what is served. Same head: nothing to do. Under
   protocol 4 the same head is landed again when the newest reveal that scored it ran on a
   menu that routes or calls differently: its full entries, their requests, prices or pick
   means changed (an entry retired, a provisional entry made full, a refresh). A carried
   menu, which differs only in its epoch, and a provisional entry joining or leaving, which
   is never picked, do not count.
3. Fetches the head by hash (at most 1 MiB; a 404 means not published yet) and checks its
   sha256.
4. Finds up to `--parity-reveals` (3) reveals among the last `--lookback` (48) that scored
   that hash (v4: that publish its picks as the seat holder's, `picks_v4.holder_picks`), and
   runs **exactly** `scripts/land_head.py`'s checks on them (it calls `land_head.land`):
   strict artifact validity, embedding profile and backbone pins, protocol, token means and
   menu (v3) or the v4 acceptance and each reveal's menu (v4), lambda, and parity, the
   product's pick equals the reveal's on every scored question: `routing_decisions` (v3), or
   (v4, where the holder answers no scored question) the holder picks every validator
   computes on the epoch's challenge list, on each list question whose prompt the reveal
   carries. Parity embeds those questions with the pinned backbone (CPU, minutes, $0); the
   embeddings are cached. Under v4 each reveal's menu is rebuilt first from the source its
   `menu` field names (`{epoch, hash, source: {epoch, hash}}`: the published menu it was
   carried from, fetched by hash and cached in `<heads-dir>/menus/`, set to the reveal's
   epoch, checked against `hash`).
5. Writes `<sha256>.npz`, `<sha256>.landed.json` (and for v4 `menus/<menu hash>.json`) into
   the heads directory, a one-line `rollback.json` (the pointer it is about to replace), a
   line in `switches.jsonl`, and last replaces `current.json` atomically. Prints
   `RESTART: <command>`.

A head that fails any check is never switched to. The current head keeps being served and
the run exits 4 (NOT SWITCHING) with the reason; the refusal is remembered for that reveal,
so later runs do not re-download or re-embed until a new reveal is published
(`--retry-refused` forces it). A refusal is an expected state, not a broken follower: a unit
lists 4 in `SuccessExitStatus` so it does not show as failed. What needs a person is a served
head that stays behind a published seat holder: from the first run that finds the holder's
head published and does not serve it, the follower keeps the time in its state file, and
once that passes `--lag-alert-hours` (`FUGAL_FOLLOW_LAG_ALERT_HOURS`, default 3; 0 never)
every run prints one line, `follow_champion: LAGGING: serving <head> while the seat holder is
<head>, for N h since <time> (alert at 3 h)`, and exits 5. Alert on that line (or on exit 5).
The clock stops when the holder is served, and is not started while the holder's head is not
published yet (the subnet publishes it ~32 epochs after commit, by design).

| Situation | What it does | Exit |
| --- | --- | --- |
| the champion is the head served (v4: on a menu that routes the same) | prints `UNCHANGED`; reads only the listing once the newest reveal is known | 0 |
| the newest reveal names no seat holder | prints `NO CHAMPION`, keeps serving | 0 |
| the champion's head is not in the store yet (404) | prints `WAITING`, keeps serving; the next run tries again | 0 |
| a new champion passes every check | lands it, writes the rollback record, switches the pointer, prints `SWITCHED` and `RESTART: <command>` | 0 |
| v4: same champion, newest reveal on a menu that routes differently | lands it again on that menu (parity on it), switches the pointer | 0 |
| another run holds the lock | prints `BUSY`, does nothing | 0 |
| `<heads-dir>/HOLD` exists | prints `HOLD`, does nothing | 0 |
| `--dry-run`, a switch would happen | runs every check, writes nothing, prints `DRY RUN: would switch` | 0 |
| v5: parity needs an input not published yet (the next reveal, whose menu the newest exam was picked on, or that menu's bytes), or too few questions could be checked yet (fewer than the minimum exam picks or own-row questions) | prints `WAITING`, not remembered as a refusal; the next run tries again | 0 |
| v5: `HELD` (the seat's evidence shows the new holder worse than the served head) | keeps serving on purpose; does not count toward the lag clock (and stops it) | 0 |
| the store serves bytes that do not hash to the champion (other bytes, truncated) | `REFUSED`, keeps serving | 4 |
| the head object is larger than `--max-head-bytes` (1 MiB) | `REFUSED`, keeps serving | 4 |
| artifact, profile, protocol, menu, lambda or parity check fails | `REFUSED`, remembered for this reveal, keeps serving | 4 |
| no reveal within `--lookback` scored the champion | `REFUSED` (parity cannot be shown), keeps serving | 4 |
| any of the 0 or 4 outcomes above while the served head has lagged a published seat holder for `--lag-alert-hours` | also prints one `LAGGING:` line | 5 |
| the reveal is a protocol this fugal-core does not serve (update fugal-core) | `REFUSED`, keeps serving | 1 |
| the pointer is unreadable or names bytes that are not its hash; no backbone; a local write error; bad arguments | says why, changes nothing | 2 |
| v5: THIS host's input is broken: its embeddings disagree with the subnet's published rows beyond the subnet's own tolerance, or the pool file is missing or unreadable, or `FUGAL_V5_1_1_BLOCK` is malformed | `LOCAL ERROR: …`, changes nothing, NOT remembered as a refusal and not counted as lag; fix the host (the server embeds with the same backbone, so its routing is suspect too) | 2 |
| v5: the root's exam embeddings named by the spec are not in the store | `UNREACHABLE: … the exam embeddings gs://…/70/emb/<epoch>.bin … are not in the store` | 3 |
| the store cannot be reached, answers 5xx, lists or serves a reveal that is not the listed one (size, MD5, `epoch_id`) or one over `--max-reveal-bytes` (96 MiB); a v4 menu whose source is not in the store yet; the time budget (`--budget`, 1200 s) spent | `UNREACHABLE` / `STOPPED`, changes nothing | 3 |

### At the v3 -> v4 switch, and while the v4 menu changes

| Situation | Rule |
| --- | --- |
| v4 has started and its seat is still empty (`champion.champion` null; v4 starts with no holder) | `NO CHAMPION`: the pointer keeps naming the last v3 champion, which keeps being served with its own v3 tables |
| the first v4 champion appears | landed on the menu its newest scoring reveal ran on, with parity on the published holder picks; `rollback.json` names the v3 head |
| another head takes the seat | landed the same way; the previous holder is kept for `--rollback` |
| the holder holds on a carried menu | `UNCHANGED` |
| a proposal joins the menu as a provisional entry | `UNCHANGED`: a provisional entry is never picked (by the validators' holder picks, nor here), whatever rows the head has for it |
| a provisional entry is made full, an entry the champion routes to is retired, or prices or pick means are refreshed | the same head is landed again on the new menu (parity there); from then a retired entry is never picked and a new full entry may be |
| the champion has no row for any full entry of the new menu | `REFUSED`: the previous menu keeps being served (the head cannot route on the new one) |

The server reads its menu file at start, so between a menu change and the next run (and
restart) it routes on the menu it has; the next run re-lands within one timer period.

It is safe to run often: one run at a time (an `flock` on `<heads-dir>/.follow.lock`, which
the kernel releases if a run dies); every file is written to a temporary name and renamed,
and the pointer is the last thing written, so a run killed at any point leaves the old
pointer, never a partial file (leftovers of a killed run are swept by the next); every
download is size-bounded and every request has a timeout; the whole run has a time budget.

### Arguments

Each has an environment variable, so a unit's `EnvironmentFile` can carry them:

| Argument | Environment | Default |
| --- | --- | --- |
| `--bucket` | `FUGAL_REVEAL_BUCKET` | `fugal-reveals` |
| `--netuid` | `FUGAL_NETUID` | `70` |
| `--heads-dir` | `FUGAL_HEADS_DIR` | `artifacts/heads` |
| `--pointer` | `FUGAL_HEAD_POINTER` | `<heads-dir>/current.json` |
| `--model` (the pinned backbone) | `FUGAL_MODEL` | `artifacts/Qwen3-0.6B` |
| `--cache` (embeddings) | `FUGAL_PARITY_CACHE` | `artifacts/parity_cache` or the user cache dir |
| `--restart-command` (printed, never run) | `FUGAL_RESTART_COMMAND` | `systemctl restart fugal.service` |
| `--budget` seconds | `FUGAL_FOLLOW_BUDGET` | `1200` |

| `--lag-alert-hours` | `FUGAL_FOLLOW_LAG_ALERT_HOURS` | `3` (0: never) |

Also `--parity-reveals`, `--lookback`, `--max-head-bytes`, `--max-reveal-bytes`,
`--timeout`, `--retry-refused`, `--dry-run`, `--rollback`.

## How the server reads the pointer

Start the server with `FUGAL_HEAD_POINTER=<heads-dir>/current.json` and **without**
`FUGAL_HEAD` (which wins when set), `FUGAL_MENU`, `FUGAL_PRICES`, `FUGAL_LAMBDA` or
`FUGAL_MODELS` (each changes picks away from the ones parity proved). At start it serves
the head the pointer names (and, for protocol 4, the menu beside it), after checking the
head's bytes against the hash in the pointer; a pointer that cannot be read, or names other
bytes, stops the server rather than serving something else. While no pointer exists yet it
serves the configured default head. The pointer is read only at start, hence the restart.

```json
{"version": 1, "head_sha256": "<64 hex>", "head": "<64 hex>.npz", "protocol": 4,
 "menu_hash": "<64 hex>", "menu": "menus/<64 hex>.json", "epoch": "e…", "uid": 12,
 "switched_at": "…"}
```

Paths are relative to the heads directory: the pointer's own directory, or `dir` (absolute)
when the pointer lives elsewhere.

### Protocol 5

A protocol 5 pointer has the same shape, with `"protocol": 5`. v5 keeps the v4 head format
and the live menu. Under v5 the subnet scores a head's real picks with RouterArena's
cost/accuracy trade-off, so each head chooses its own price, and the server routes a v5 head
at the head's **own** `lam`. That `lam` must be a finite number in (0, 10000]. Under v4 the
server uses the benchmark lambda 1 instead.

A v5 head's numbers are not chances of a right answer: the subnet pays on its real picks,
not on the size of its numbers, so they only order the entries. The server reports them as
scores (`scores_are_odds: false`, `odds: null`; see [INTEGRATION.md](INTEGRATION.md)). With a
tiny `lam` (the head served on 2026-12-04 has `lam` 1e-06) price barely enters the pick
formula itself (`lam × pick cost` is far below one odds step of 1e-4), so whatever weight
price has was trained into the head's rows by its miner.

When a server is given `FUGAL_MENU` directly rather than a pointer, set
`FUGAL_PROTOCOL=5` for a v5 head. `land_head.py --protocol 5` prints it.

A v5 reveal names the holder in `seat_v5.state.holder`; it has no `champion` block.

Parity compares the product's picks with the holder's picks in the reveal's
`exam_spec_v5`. That spec is published in the reveal of E−2 for epoch E. Its picks are made
on the menu of epoch E−1 from protocol v5.1.1 (block 9,642,240 on finney, netuid 70; on any
other chain the block in `FUGAL_V5_1_1_BLOCK`, off while unset, as the subnet reads it;
fugal-subnet `v5_epoch.spec_menu_epoch`; the
next reveal's `menu` field, fetched from the bucket when it is not one of the scoring
reveals), and on the publishing reveal's own menu before it. Until the next reveal is
published the newest scoring reveal waits: it is checked on a later run (`WAITING` when no
older scoring reveal can be checked meanwhile).

Which embeddings: from v5.1 an exam asks some questions with their options remixed (the
spec's `remix`), so their text is not the pool's, and the root computes the exam's
embeddings once and publishes them (`<netuid>/emb/<exam epoch>.bin`, their sha256 in the
spec's `emb`); every validator picks on those bytes. Parity therefore reads them (checked
against `emb`, cached by hash under `<cache>/exam-emb/`) and requires the product's pick to
equal the published pick on **every** exam question, exactly. It then checks this host's own
backbone on the questions it can embed (in the pool, not remixed): its rows must agree with
the root's under the subnet's own rule (every element within 1e-4, cosine at least 0.99999),
and its picks must equal the published ones, except a near-tie: a pick that differs where
the two entries' utilities on the root's rows are within 2 odds steps (2/10,000). Measured on
finney (e00026800-e00026811, 233 unremixed questions) this host's rows of the same text
differ from the root's by at most 4.8e-7 and move a logit by at most 8.5e-7, against odds
thresholds at least 4e-4 apart, so noise moves an entry's odds by at most one step and a
flip needs a gap of at most two. Near-ties are logged and counted, at most 2% of the own-row
questions (rounded down), and parity needs at least 50 exam picks and 16 own-row questions
in all (`land_head.py --near-tie-share`, `--min-parity-questions`, `--min-own-questions`).
A spec that names no exam embeddings (v5 before v5.1) is checked as before: the pool's
`route_text` embedded here, every pick exact. Parity therefore still needs the pool file
that fugal-subnet `scripts/build_pool_v5.py` writes: pass it with `--pool` or
`FUGAL_V5_POOL`.

Why (2026-12-04/05): the follower refused every new holder for a day, `parity FAILED` at
53/54 to 60/61 picks equal, or "the menu does not price the entries as the reveal's
exam_costs_v5". Every wrong pick was of a remixed question (16 of 16), and every mispriced
exam was priced by the next epoch's menu (8 of 8); on the root's exam embeddings and the
right menu all 904 published holder picks are equal. `tests/test_v5_parity.py` and
`tests/fixtures/v5/parity_2026-12.json` (scripts/make_v5_parity_fixture.py) record it.

`--gate` (`FUGAL_FOLLOW_GATE`, default `on`) holds a switch when the seat evidence shows the
new champion worse than the head served now. In that case the run exits 0 with `HELD`, and
the champion is checked again on the next run. A take, which beats the holder by the
margin, passes the gate and logs its bound. If no comparison of the two heads is
published, the subnet's seat rule decides.

Parity also checks that the menu prices every entry exactly as the reveal's `exam_costs_v5`
(the exam's pick costs, in nanodollars): a menu the product rebuilt differently is refused
before any pick is compared.

The root publishes a seat holder's head bytes (`heads/<netuid>/<sha256>.npz`) only once the
head is 32 epochs past its commitment (the reveal's `heads.json` lists it under
`not_yet_due` with the epoch it is due). Until then the follower prints `WAITING` and keeps
serving what it serves; a new champion is therefore followed up to about 32 epochs (~38 h)
after it was committed, not when it takes the seat.

`tests/test_v5.py` proves parity against fugal-subnet's own `exam_v5.exam_picks`, using
fixtures that `scripts/make_v5_fixtures.py` records (a synthetic epoch) and that
`scripts/make_v5_real_fixture.py` records from live finney data (the reveal of e00026643,
the menu it names, a published head at five lams, and the pinned v5 embeddings' rows).
The live-data fixture itself (it holds a published miner head) is not part of the public
tree, and `tests/test_v5.py::RealFinney` skips without it.

## Wiring it into a deployment (systemd example; documentation only)

The follower runs unprivileged as the service user; a path unit watches the pointer and a
root oneshot restarts the server when it changes. Nothing here is installed by this
repository; adapt names and paths.

`/etc/fugal/follow.env` (mode 0640):

```ini
FUGAL_HEADS_DIR=/var/lib/fugal/heads
FUGAL_HEAD_POINTER=/var/lib/fugal/heads/current.json
FUGAL_MODEL=/opt/fugal-core/artifacts/Qwen3-0.6B
FUGAL_PARITY_CACHE=/var/cache/fugal/parity
FUGAL_RESTART_COMMAND=systemctl restart fugal.service
```

`/etc/systemd/system/fugal-follow.service`:

```ini
[Unit]
Description=Fugal: follow the subnet champion (land and point; no restart)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=fugal
EnvironmentFile=/etc/fugal/follow.env
WorkingDirectory=/opt/fugal-core
ExecStart=/opt/fugal-core/.venv/bin/python scripts/follow_champion.py
# A parity run embeds a few hundred questions on CPU; the script's own budget is 1200 s.
TimeoutStartSec=1500
Nice=10
MemoryMax=4G
# Exit 4 (not switching: the champion's head was refused, the served head is kept) is an
# expected state, not a failure. Exit 5 (LAGGING: the served head has lagged a published seat
# holder past --lag-alert-hours), 1 (a protocol this fugal-core does not serve), 2 (local or
# usage error) and 3 (unreachable) mark the unit failed: alert on them.
SuccessExitStatus=4
```

**What `SuccessExitStatus=4` changes, and what must watch it.**

- A refusal no longer shows the unit as failed. With 4 counted as success, an `OnSuccess=`
  hook on the unit (an applier unit of your own that makes the server serve
  what the pointer names) now also runs after a refusal. That is safe because it is
  idempotent: a refusal never touches the pointer, so the hook finds nothing changed and
  restarts nothing.
- Exit 5 (LAGGING) is NOT in `SuccessExitStatus`: the unit fails, and `OnSuccess=` hooks do
  not run (nothing to apply: the pointer did not change either). Exit 1, 2 and 3 fail the
  unit as before.
- With refusals counted as success, a refusal is silent until the lag passes
  `--lag-alert-hours` (default 3 h). **Something must watch for it**, or a stuck follower
  goes unnoticed: alert on the unit entering `failed` (exit 5, also 1/2/3), or on a
  `follow_champion: LAGGING:` line in `journalctl -u fugal-follow`. A deliberate `HELD`
  never trips it.
- First run after deploying a new fugal-core: make it a dry run inside the unit (it gets
  the unit's environment and mounts): put `FUGAL_FOLLOW_ARGS=--dry-run --retry-refused` in
  the unit's `EnvironmentFile` args file, `systemctl start fugal-follow.service`, read
  `journalctl -u fugal-follow -n 40`, then remove the line so the timer runs live.

`/etc/systemd/system/fugal-follow.timer`:

```ini
[Unit]
Description=Run fugal-follow every five minutes

[Timer]
OnBootSec=2min
OnUnitInactiveSec=5min
RandomizedDelaySec=30

[Install]
WantedBy=timers.target
```

`/etc/systemd/system/fugal-restart.path` and `fugal-restart.service`, so a switch (or a
rollback) restarts the server, and nothing else does:

```ini
# fugal-restart.path
[Unit]
Description=Restart Fugal when the head pointer changes

[Path]
PathChanged=/var/lib/fugal/heads/current.json
Unit=fugal-restart.service

[Install]
WantedBy=multi-user.target

# fugal-restart.service
[Unit]
Description=Restart Fugal on a new head

[Service]
Type=oneshot
ExecStart=/bin/systemctl restart fugal.service
```

The server unit (`fugal.service`, as in [INTEGRATION.md](INTEGRATION.md) "Keeping it
running") adds `Environment=FUGAL_HEAD_POINTER=/var/lib/fugal/heads/current.json` and does
not set `FUGAL_HEAD`. Enable with `systemctl enable --now fugal-follow.timer
fugal-restart.path`. Check with `journalctl -u fugal-follow -n 30` (the last line says what
happened) and `curl -s localhost:8090/health` (`router.head_sha256`, `epoch`, `uid`, and for
v4 `menu_hash`).

A deployment without a path unit can instead run the printed `RESTART:` command itself, from
a wrapper that runs it only when the follower's output ends with that line.

## Rolling back, and pausing

```bash
python scripts/follow_champion.py --rollback      # same environment as the timer
```

serves the head `rollback.json` names again (its bytes are re-checked; after the first
switch, there is no previous pointer and the pointer is removed, so the default head is
served), writes `<heads-dir>/HOLD` so the timer does not switch straight back, and prints the
restart command (the path unit restarts the server). Delete `HOLD` to follow again. Creating
`HOLD` by hand pauses following without a rollback. Every head ever landed stays in the
heads directory with its record; `switches.jsonl` lists every switch.

## What this does not do

- It does not decide that a new champion is **better** for the product than the head served
  now; the subnet's seat decided that. Gate C ([EVALUATION.md](EVALUATION.md)) remains a
  manual judgement.
- It trusts the reveal bucket to hold the root validator's reveals: it does not check a
  reveal against the root's on-chain commitment. Parity binds the head to what the reveal
  says it routed, not the reveal to the chain.
- It never calls a model and needs no API key.

## Running it as a service

The unit and timer shapes are shown above; the operator's own unit files are not part of this
repository.
