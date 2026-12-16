#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
make_v5_fixtures.py — record what fugal-subnet's own protocol v5 code publishes for a
synthetic epoch, so the product's v5 reader, landing and parity are tested against it.

    python scripts/make_v5_fixtures.py --subnet ~/fugal-subnet --commit v5/integration

As make_v4_fixtures.py: the subnet's `fugal_subnet` package at --commit is extracted to a
temporary directory and run with the subnet's pinned numpy; nothing of the subnet is
imported into the product. The synthetic epoch, on the subnet's seed menu:

- two heads of two coldkeys (W, b from the v4 fixture builders), each with its OWN lam
  (holder 20, challenger 5), on N questions whose embeddings are B.hidden(N, HSEED);
- their picks: exam_v5.exam_picks (the v4 pick at the head's own lam, priced per entry);
- the exam spec: exam_v5.build_spec, published as v5_epoch.spec_reveal does;
- the seat, two ways, by seat_v5.decide on synthetic paired items: "hold" (the challenger
  does not beat the holder) and "take" (it does, by 2 S-points a question), published as
  v5_epoch.score_epoch does (`seat_v5: {state, evidence}`).

The fixtures store the subnet's outputs (spec, seat blocks, picks, hashes); the product
rebuilds heads and embeddings from the same builders and checks they hash the same.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "tests", "fixtures", "v5")
N, HSEED = 80, 5150
HEADS = {                     # name -> (v4 fixture case, lam, coldkey, hotkey, first commit block)
    "holder": (("seed", "extra", 12, 3.0, None, 96, 102, False, "f8", False), 20.0, "ck-a", "hk-a", 100),
    "challenger": (("seed", "all", 11, 1.5, None, 96, 101, False, "f4", False), 5.0, "ck-b", "hk-b", 200),
}
RING = [("hk-a", "ck-a"), ("hk-b", "ck-b"), ("hk-c", "ck-c"), ("hk-d", "ck-d"), ("hk-e", "ck-e")]
NONCE = b"fugal-core v5 fixtures"


def v4_builders():
    spec = importlib.util.spec_from_file_location(
        "make_v4_fixtures", os.path.join(REPO, "scripts", "make_v4_fixtures.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def head_npz(rows, W, b, lam):
    """A v4-format head (the format v5 keeps) with its own lam."""
    import numpy as np
    B = v4_builders()
    z = {"W": W, "b": b, "models": np.asarray(rows), "contract": np.asarray(B.CONTRACT),
         "profile_id": np.asarray(B.PROFILE_ID), "backbone_revision": np.asarray(B.REVISION),
         "provenance": np.asarray("make_v5_fixtures"), "lam": np.asarray(lam)}
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def heads(menus):
    """{name: (rows, W, b, head bytes)} for HEADS on the builders' menus."""
    B = v4_builders()
    out = {}
    for name, (case, lam, *_rest) in HEADS.items():
        _, rows, W, b, _, _ = B.case_inputs(menus, case)
        out[name] = (rows, W, b, head_npz(rows, W, b, lam))
    return out


def child(root, out_dir, commit, branch):
    sys.path.insert(0, root)
    from fugal_subnet import config, exam_v5, head_eval, seat_v5, v5_epoch
    from fugal_subnet import menu_state as ms

    B = v4_builders()
    seed_raw = ms.canonical_json(ms.seed_state(B.FIRST_EPOCH))
    menus = dict(B.menu_variants(json.loads(seed_raw)))
    state = ms.from_json(menus["seed"])
    H = B.hidden(N, HSEED)
    qids = [f"v5q{i:04d}" for i in range(N)]
    built = heads(menus)
    hashes, picks = {}, {}
    for name, (_rows, _W, _b, data) in built.items():
        h = hashlib.sha256(data).hexdigest()
        hashes[name] = h
        picks[h] = list(exam_v5.exam_picks(head_eval.load_head_v4(data), state, H))
    full = [e.id for e in state.entries if ms.is_full(e)]
    baseline = full[0]
    epoch = state.epoch
    spec = exam_v5.build_spec(epoch + v5_epoch.SPEC_LAG, v5_epoch.spec_nonce(NONCE, epoch + 2),
                              picks, full, qids, RING, baseline)
    costs = {e: int(c * v5_epoch.NANO) for e, c in sorted(ms.pick_costs(state).items())}
    spec_fields = v5_epoch.spec_reveal(spec, costs)

    unit = int(config.BOUND_UNITS_PER_POINT_V4)
    n = seat_v5.N_MIN
    ha, hb = hashes["holder"], hashes["challenger"]
    contenders = [seat_v5.Contender(head=hashes[k], coldkey=HEADS[k][2], hotkey=HEADS[k][3],
                                    first_commit_block=HEADS[k][4]) for k in HEADS]

    def decide(edge):
        def items(x, y):
            v = edge if (x, y) == (hb, ha) else (-edge if (x, y) == (ha, hb) else 0)
            return {"s": [v] * n}

        def base(x):
            return {"s": [2 * unit] * n}
        d = seat_v5.decide(seat_v5.SeatStateV5(ha, epoch - 5, ()), epoch, contenders, items, base)
        return {v5_epoch.SEAT_KEY: {"state": d.state.to_reveal(),
                                    "evidence": v5_epoch._jsonable(d.evidence)}}, d.event

    hold, ev_hold = decide(0)
    take, ev_take = decide(2 * unit)
    assert (ev_hold, ev_take) == ("hold", "take"), (ev_hold, ev_take)
    doc = {
        "source": {"subnet_commit": commit, "branch": branch},
        "first_epoch": B.FIRST_EPOCH, "menu_sha256": ms.menu_hash(state),
        "n": N, "hidden_seed": HSEED, "H_sha256": B.sha(H), "question_ids": qids,
        "heads": {k: {"sha256": hashes[k], "lam": HEADS[k][1], "case": list(HEADS[k][0])}
                  for k in HEADS},
        "picks": picks, "spec_fields": spec_fields,
        "scenarios": {"hold": hold, "take": take},
        "units_per_point": unit,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=0, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out_dir, "menu_seed.json"), "wb") as f:
        f.write(menus["seed"])


def main():
    ap = argparse.ArgumentParser(prog="python scripts/make_v5_fixtures.py", description=__doc__.split("\n")[1])
    ap.add_argument("--subnet", default=os.environ.get("FUGAL_SUBNET_DIR",
                                                       os.path.expanduser("~/fugal-subnet")))
    ap.add_argument("--commit", default="origin/main", help="a commit or branch of the subnet")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--python", help="a python with the subnet's pinned numpy (e.g. the subnet's "
                                     ".venv/bin/python); default: uv's cached numpy==2.2.6")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--root", help=argparse.SUPPRESS)
    ap.add_argument("--branch", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args.root, args.out, args.commit, args.branch)
    commit = subprocess.run(["git", "-C", args.subnet, "rev-parse", "--verify", args.commit + "^{commit}"],
                            capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", args.subnet, "archive", commit, "fugal_subnet"],
                                 capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as t:
            t.extractall(tmp, filter="data")
        # The subnet's pinned numpy: its own venv's python when given, else a cached uv env.
        runner = ([args.python] if args.python else
                  ["uv", "run", "--offline", "--no-project", "--python", "3.12", "--with",
                   "numpy==2.2.6", "python"])
        cmd = [*runner, "-I", os.path.abspath(__file__), "--child", "--root", tmp,
               "--out", os.path.abspath(args.out), "--commit", commit, "--branch", args.commit]
        subprocess.run(cmd, check=True, cwd=tmp)


if __name__ == "__main__":
    sys.exit(main())
