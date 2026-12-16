#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
verify_subnet_parity.py — does core pick what the subnet recorded, question by question?

For every (head, reveal) pair where the reveal's `head_hashes[uid]` equals the sha256 of the
head file's bytes, embed the reveal's scored questions with core's own serving embedder, run
the head through core's own serving loader (default config: no FUGAL_PRICES / FUGAL_LAMBDA /
FUGAL_MODELS), and compare each pick with `routing_decisions[uid]`.

    python verify/verify_subnet_parity.py --head H.npz --reveal R.json [--reveal URL ...]
    python verify/verify_subnet_parity.py --heads-dir DIR --reveals-dir DIR
    python verify/verify_subnet_parity.py --head H.npz --mainnet-latest 6

$0: one local forward pass per question (cached in artifacts/parity_cache/), no worker calls.
Reveals may be public URLs (https://storage.googleapis.com/fugal-reveals/70/e<epoch>/reveal.json).
A head that protocol 4 reveals name as the seat holder is checked the v4 way: on the menu each
reveal ran on (rebuilt from the published source its `menu` field names, fetched by hash from
--bucket, checked, cached in --menu-cache), core's exact v4 pick against the holder picks the
reveal publishes (`picks_v4.holder_picks`) on every challenge-list question with a prompt.
Exit 0 only when at least one pair was checked and every pick matched.

    python verify/verify_subnet_parity.py --synthetic-v2 [--subnet ~/fugal-v012]

Head format 2 (one hidden layer, fugal-subnet v0.12.0) before any such head is seated: on
synthetic format-2 heads (tests/fixtures/head_v2: named heads, ones built on binary32 ties
and odds thresholds, random ones), core's odds and picks at each head's own lam against the
subnet's own head_odds.picks_and_odds_v4 / exam_v5.exam_picks. With --subnet the expected
values are computed now from that checkout (its .venv python, `--commit`, default
release/v0.12.0; scripts/make_head_v2_fixtures.py); without it, the recorded fixtures are
used. No backbone, no network, $0.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fugal import subnet, use_utf8  # noqa: E402

GCS_LIST = "https://storage.googleapis.com/storage/v1/b/fugal-reveals/o?prefix=70/"
GCS_OBJ = "https://storage.googleapis.com/fugal-reveals/"


def mainnet_latest(n):
    """URLs of the newest n public SN70 reveals (free reads, no key)."""
    import urllib.request
    names, token = [], None
    while True:
        url = GCS_LIST + (f"&pageToken={token}" if token else "")
        with urllib.request.urlopen(urllib.request.Request(
                url, headers={"User-Agent": "fugal-core-parity"}), timeout=60) as r:
            page = json.loads(r.read().decode("utf-8"))
        names += [o["name"] for o in page.get("items", []) if o["name"].endswith("reveal.json")]
        token = page.get("nextPageToken")
        if not token:
            break
    return [GCS_OBJ + name for name in sorted(names)[-n:]] if n > 0 else []


def collect(args):
    heads = list(args.head or [])
    if args.heads_dir:
        heads += sorted(glob.glob(os.path.join(args.heads_dir, "*.npz")))
    reveals = list(args.reveal or [])
    for d in args.reveals_dir or []:
        reveals += sorted(set(glob.glob(os.path.join(d, "*.json")))
                          | set(glob.glob(os.path.join(d, "*", "reveal.json"))))
    if args.mainnet_latest:
        reveals += mainnet_latest(args.mainnet_latest)
    return heads, reveals


def load_reveals(sources):
    out = []
    for src in sources:
        try:
            reveal, _ = subnet.read_reveal(src)
        except (OSError, ValueError) as e:
            print(f"  ! cannot read {src}: {e}")
            continue
        if "routing_decisions" in reveal and "questions" in reveal:
            out.append((src, reveal))
    return out


def is_v4_head(path, reveals):
    """True when some reveal publishes this head's picks as the v4 seat holder's and every
    reveal that scored it is a protocol v4 reveal."""
    with open(path, "rb") as f:
        h = subnet.sha256_bytes(f.read())
    scoring = [r for _, r in reveals if subnet.uids_for_hash(r, h) or subnet.holder_of(r) == h]
    return (any(subnet.holder_of(r) == h for r in scoring)
            and all(int(r.get("protocol_version") or 1) == 4 for r in scoring))


def check(heads, reveals, embed, quiet=False, menus=None):
    """-> (rows, problems). rows: one dict per checked pair. `menus` (a menu_v4.MenuStore)
    serves the menus of v4 reveals."""
    rows, problems = [], []
    for path in heads:
        try:
            if menus is not None and is_v4_head(path, reveals):
                results, probs, head_hash, version = subnet.run_parity_v4(
                    path, reveals, embed, menus.for_reveal)
            else:
                results, probs, head_hash, version = subnet.run_parity(path, reveals, embed)
        except (ValueError, SystemExit) as e:
            problems.append(f"{os.path.basename(path)}: not checkable: {e}")
            continue
        problems += [f"{os.path.basename(path)}: {p}" for p in probs]
        for r in results:
            rows.append({"head": os.path.basename(path), "head_sha256": head_hash, "protocol": version,
                         "epoch": r.epoch_id, "uid": r.uid, "n": r.n, "mismatches": len(r.mismatches),
                         "min_gap": r.min_gap, "detail": r.mismatches[:5]})
            if not quiet:
                state = "MATCH" if r.ok else f"{len(r.mismatches)} MISMATCH"
                print(f"  {r.epoch_id}  uid {str(r.uid):>4}  {head_hash[:12]}  v{version}  "
                      f"{r.n - len(r.mismatches):>3}/{r.n}  {state}"
                      + (f"  (min top-2 gap {r.min_gap:.4f})" if r.min_gap != float('inf') else ""),
                      flush=True)
                for m in r.mismatches[:5]:
                    print(f"      {m['question_id']}: core {m['core']} ({m['core_utility']}) vs "
                          f"reveal {m['reveal']} ({m['reveal_utility']})")
    return rows, problems


def synthetic_v2(subnet_dir=None, commit="release/v0.12.0", python=None):
    """Core's format-2 odds and picks vs the subnet's (module docstring). -> (heads, cells,
    picks, mismatches): `mismatches` lists (head, question, what differs)."""
    import tempfile
    from pathlib import Path

    import numpy as np
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import make_head_v2_fixtures as G
    from fugal import head_v2, menu_v4
    fix = Path(REPO, "tests", "fixtures", "head_v2")
    with tempfile.TemporaryDirectory() as d:
        if subnet_dir:
            py = python or os.path.join(subnet_dir, ".venv", "bin", "python")
            G.main(["--subnet", subnet_dir, "--commit", commit, "--python", py, "--out", d])
            fix = Path(d)
        cases = json.loads((fix / "cases.json").read_text())
        menu = menu_v4.parse((fix / "menu_seed.json").read_bytes())
    B = G.v4_builders()
    H = B.hidden(cases["n"], cases["hidden_seed"])
    ids = list(menu.ids())
    heads = G.all_heads(ids)
    cells = picks = 0
    bad = []
    for name, case in cases["heads"].items():
        data, _ = heads[name]
        if subnet.sha256_bytes(data) != case["sha256"]:
            bad.append((name, None, "the head does not rebuild to the subnet's bytes"))
            continue
        z = head_v2.load_v4(data)
        Q = H if not name.startswith("fuzz") else H[:cases["fuzz_questions"]]
        odds, got = menu_v4.picks_and_odds(None, None, [str(m) for m in z["models"]], menu, Q,
                                           lam=menu_v4.head_lam_v5(z["lam"]), mlp=head_v2.mlp_of(z))
        want = np.asarray(case["odds"])
        cells += int((want >= 0).sum())
        picks += len(case["picks"])
        for q in np.flatnonzero((odds != want).any(axis=1)).tolist():
            bad.append((name, q, "odds"))
        for q, (g, w) in enumerate(zip(got, case["picks"], strict=True)):
            if (g or "") != w:
                bad.append((name, q, f"pick core {g} vs subnet {w}"))
    return len(cases["heads"]), cells, picks, bad, cases["source"]


def main():
    use_utf8()
    ap = argparse.ArgumentParser(prog="python verify/verify_subnet_parity.py",
                                 description="Core picks vs a reveal's routing_decisions. $0.")
    ap.add_argument("--head", action="append", help="head .npz (repeatable)")
    ap.add_argument("--heads-dir", help="every *.npz in this directory")
    ap.add_argument("--reveal", action="append", help="reveal path or URL (repeatable)")
    ap.add_argument("--reveals-dir", action="append",
                    help="*.json and */reveal.json under this directory (repeatable)")
    ap.add_argument("--mainnet-latest", type=int, default=0, metavar="N",
                    help="also fetch the newest N public SN70 reveals")
    ap.add_argument("--model", default=None, help="backbone dir (default FUGAL_MODEL or artifacts/)")
    ap.add_argument("--cache", default=subnet.default_parity_cache(REPO),
                    help="embedding cache dir ('' disables)")
    ap.add_argument("--json", help="write per-pair results here")
    ap.add_argument("--bucket", default="fugal-reveals", help="v4: where menus are read from")
    ap.add_argument("--netuid", type=int, default=70)
    ap.add_argument("--menu-cache", default=None,
                    help="v4: menus cached by hash (default: menus/ in the parity cache)")
    ap.add_argument("--synthetic-v2", action="store_true",
                    help="format-2 heads: core vs the subnet on synthetic heads (no backbone)")
    ap.add_argument("--subnet", help="--synthetic-v2: compute the expected values from this "
                                     "fugal-subnet checkout now (else the recorded fixtures)")
    ap.add_argument("--commit", default="release/v0.12.0", help="--subnet: the commit to run")
    args = ap.parse_args()

    if args.synthetic_v2:
        n, cells, picks, bad, source = synthetic_v2(args.subnet, args.commit)
        print(f"\n  format-2 parity vs fugal-subnet {source['subnet_commit'][:12]} "
              f"({'computed now' if args.subnet else 'recorded fixtures'}): {n} heads, "
              f"{cells} odds cells, {picks} picks; {len(bad)} mismatch(es)")
        for name, q, what in bad[:10]:
            print(f"  ! {name} q{q}: {what}")
        sys.exit(0 if n and not bad else 1)

    heads, sources = collect(args)
    if not heads or not sources:
        ap.error("need at least one head and one reveal")
    reveals = load_reveals(sources)
    print(f"\n  subnet parity: {len(heads)} head(s), {len(reveals)} reveal(s); "
          f"no worker calls, $0\n")
    embed = subnet.Embedder(args.model, args.cache or None)
    from fugal import menu_v4
    cache = args.menu_cache or (os.path.join(args.cache, "menus") if args.cache else None)
    menus = menu_v4.MenuStore(cache, bucket=args.bucket, netuid=args.netuid)
    rows, problems = check(heads, reveals, embed, menus=menus)

    n_pairs = len(rows)
    bad = [r for r in rows if r["mismatches"]]
    total = sum(r["n"] for r in rows)
    wrong = sum(r["mismatches"] for r in rows)
    print(f"\n  {n_pairs} pair(s), {total - wrong}/{total} picks equal, "
          f"{len(bad)} pair(s) with mismatches, {len(problems)} problem(s)")
    for p in problems:
        print(f"  ! {p}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"pairs": rows, "problems": problems}, f, indent=1)
    if n_pairs == 0:
        print("  FAIL: no head was scored by any given reveal; nothing was proven.")
        sys.exit(1)
    sys.exit(0 if not bad and not problems else 1)


if __name__ == "__main__":
    main()
