# Landing a subnet head: from "a champion took the seat" to "your server serves it"

One verified command lands the head; everything around it is checking and deploying. Each
step says who does it and what proves it worked. No step makes a paid call.

Background: [HEAD_FORMAT.md](HEAD_FORMAT.md) "Two profiles" (what a subnet head is, and the
decision rule), [EVALUATION.md](EVALUATION.md) "Gate C" (what "better" can mean at $0).

**Never commit a miner head into this repo.** The licence miners grant on their heads is an
open question. Heads live in `artifacts/heads/` (gitignored) and on the server, and are served
with `FUGAL_HEAD`. This repository ships no trained head (`data/router_head.npz` is not part
of it); wherever these docs say "the July head" they mean that withheld v1 research head.

## 0. Once per machine

```bash
git checkout <the commit with fugal/subnet.py>       # locally and on the server
python scripts/fetch_backbone.py                      # pinned Qwen3-0.6B; hashes are checked at load
```

Parity and gate C need torch + transformers (any env that runs `python -m fugal --route`).
Reveals are public: `https://storage.googleapis.com/fugal-reveals/70/e<epoch>/reveal.json`.

## 1. A champion took the seat (read the reveal)

The validator's reveal says so: `champion.event` is `"first"` or `"take"`, `champion.champion`
is the head's sha256, `v2_state.serving[<sha256>]` is its uid and `v2_state.owners[<sha256>]`
its hotkey.

```bash
curl -s https://storage.googleapis.com/fugal-reveals/70/e000NNNNN/reveal.json | python -c "
import json,sys; r=json.load(sys.stdin); c=r['champion']; h=c['champion']; s=r['v2_state']
print(r['epoch_id'], c['event'], h, 'uid', s['serving'].get(h), 'hotkey', s['owners'].get(h))"
```

Note every epoch id in which that hash served: those reveals are the parity evidence.

## 2. Pull the head

Validators keep every scored head, named by its hash. The follower (see
[FOLLOWING_THE_CHAMPION.md](FOLLOWING_THE_CHAMPION.md)) fetches a seat holder's head by hash
from the public store; by hand, put the file anywhere outside this repo, for example
`~/heads/champions/<sha256>.npz`. The file name is not trusted; step 3 hashes the bytes.

## 3. Land it (one command)

```bash
python scripts/land_head.py ~/heads/champions/<sha256>.npz \
    --sha256 <sha256 from the reveal> \
    --reveal https://storage.googleapis.com/fugal-reveals/70/e000NNNNN/reveal.json \
    --reveal https://storage.googleapis.com/fugal-reveals/70/e000NNNNM/reveal.json \
    --check-openrouter
```

It refuses (exit 2, nothing written) unless all of these hold, in order: the bytes hash to
`--sha256`; the archive loads with pickle disabled and passes strict validation; the
embedding profile and backbone revision are the pinned ones; `cost_profile_id` names protocol
v2, its token means equal the reviewed manifest, every model is on the v2 menu (and listed on
OpenRouter); `lam` is 1.0; and on **every** given reveal that scored the hash, core's picks
equal `routing_decisions[uid]` for every question. Give it at least the last three epochs it
served; more is better, the embeddings are cached.

On success it writes `artifacts/heads/<sha256>.npz` and `artifacts/heads/<sha256>.landed.json`
(netuid, epoch, uid, hotkey, head hash, reveal URL and its hash, per-reveal parity counts,
UTC time, core commit). `GET /health` reports that record. It never touches
`data/router_head.npz` unless you pass `--install-default`, which you should not.

**Protocol v4** (unreleased): add `--protocol 4` and pass `--sha256` the reveal's
`champion.champion`. The head is checked with the v4 acceptance (no token means or cost
profile needed; W and b little-endian float32 or float64; up to 72 rows keyed by menu entry
id). The given reveals that publish its picks as the seat holder's
(`picks_v4.holder_picks`) must be v4 reveals; each one's menu is rebuilt from the source its
`menu` field names (`{epoch, hash, source: {epoch, hash}}`; the source fetched by hash from
`--bucket`, default `fugal-reveals`, checked and cached in `--menu-cache`). Parity: on each
reveal's own menu, core's pick equals the published holder pick on every challenge-list
question whose prompt the reveal carries (the scored slice). The v4 holder answers no scored
question, so `routing_decisions` are not used. A provisional entry (a proposal that joined
and has not been decided, `scored_from` 2^53 - 1) is never picked, by the validators or here;
rows for it are reported and not read. The newest menu is written beside the head as
`artifacts/heads/menus/<menu hash>.json`; serve the head with `FUGAL_MENU` naming it (the
command printed at the end). `--install-default` is refused.

To do all of this automatically whenever the seat changes, see
[FOLLOWING_THE_CHAMPION.md](FOLLOWING_THE_CHAMPION.md).

## 4. Gate it (is it better?)

```bash
python verify/gate_c.py --head artifacts/heads/<sha256>.npz \
    --reveal <every v2 reveal URL so far> [--pool pool_v2.json.gz] --json gate_c_<sha8>.json
```

Read (a): candidate minus the best single v2 model, with a 95% interval, and the cost ratio.
**Ship on a resolved result or an explicit operator decision**, never on a point estimate. An
interval spanning zero means "not enough exploration yet", not "tie". (b), the July head,
is not measurable on v2 data and the script says so; do not imply otherwise. Archive the
JSON with the date; it is the evidence behind any claim about the new head.

## 5. Deploy

Run this server (or your own service that imports `fugal.router`) with the landed head:

```bash
scp artifacts/heads/<sha256>.npz artifacts/heads/<sha256>.landed.json server:/opt/fugal/heads/
ssh server
  cd /path/to/fugal-core && git pull && git checkout <commit>      # this code, same as local
  python verify/verify_subnet_parity.py --head /opt/fugal/heads/<sha256>.npz \
      --reveal https://storage.googleapis.com/fugal-reveals/70/e000NNNNN/reveal.json
  # in the service's environment file:  FUGAL_HEAD=/opt/fugal/heads/<sha256>.npz
  # and make sure FUGAL_PRICES, FUGAL_LAMBDA and FUGAL_MODELS are NOT set
  sudo systemctl restart <your fugal service>
  curl -s localhost:8090/health      # router.source "subnet", head_sha256, epoch, uid, hotkey
  curl -s -X POST localhost:8090/v1/route -H 'Content-Type: application/json' \
       -d '{"query":"what is 15% of 240?"}'          # $0; picks a v2 model
```

This server knows one shared token or an anonymous public tier; it has no per-user accounts or
billing. Put an account layer in front of it if you need one. The OpenRouter key must be
allowed to call every model the head can pick. Re-run parity on the machine that serves
(CPU architecture can move embeddings slightly).

## 6. Roll back

Point `FUGAL_HEAD` at the previous head in `/opt/fugal/heads/` (keep them all) and restart.
`/health` shows `router.source` and `head_sha256`, so you can see which one is live.
Rolling back needs no parity run: every head in that directory was landed by step 3.

## What must never happen

- committing a miner head, or `data/router_head.npz` after `--install-default`;
- editing, re-pricing or "refreshing" anything in `data/subnet/` (it is consensus; the code
  refuses an edited file). When the subnet changes its tables, copy the new files and
  update `data/subnet/SOURCE.json` in a reviewed commit;
- serving a subnet head with `FUGAL_LAMBDA`, `FUGAL_MODELS` or live `FUGAL_PRICES` while
  claiming its subnet scores: each of those changes the picks the scores were earned with.
