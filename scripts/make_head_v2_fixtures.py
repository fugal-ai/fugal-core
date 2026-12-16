#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
make_head_v2_fixtures.py — record the odds and picks fugal-subnet's own code gives format-2
(hidden-layer) heads, so the product's port (fugal/head_v2.py, menu_v4) is tested against it.

    python scripts/make_head_v2_fixtures.py --subnet ~/fugal-v012 --commit release/v0.12.0 \
        --python ~/fugal-v012/.venv/bin/python

As make_v5_fixtures.py: the subnet's `fugal_subnet` package at --commit is extracted to a
temporary directory and run in a child process with the subnet's numpy; nothing of the
subnet is imported into the product. On the v5 fixtures' seed menu and embeddings (80
questions, B.hidden(80, 5150)), for each head built by the pure builders below:

- `head_eval.load_head_v4(bytes, v2_rules=True)` (the validators' loader from the v5.1.1
  block) accepts or refuses it;
- for an accepted head, `head_odds.picks_and_odds_v4` at the head's own lam
  (`exam_v5.head_lam`): the odds of every entry and the picks (`exam_v5.exam_picks`), which
  are what the exam spec publishes as the head's picks. The child also asserts the
  subnet's fast path equals its exact path (`head_v2.forward` == `forward_exact`).

Heads: three named ones ("wide": H 64, float32, a row off the menu; "narrow": H 7, float64,
rows for every other entry; "boundary": units whose pre-activation sits exactly on a binary32
tie or at -2^-150, and outputs exactly on odds thresholds, so the fast path's band cannot
decide and the exact path does), FUZZ random heads (H 1..64, scales up to the cap) on the
first FUZZ_Q questions, and refusal cases. The fixtures store hashes and results, not arrays.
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
OUT = os.path.join(REPO, "tests", "fixtures", "head_v2")
N, HSEED = 80, 5150                       # the v5 fixtures' questions (tests/v5_reveals.py)
FUZZ, FUZZ_Q = 24, 12
CAP_HIDDEN = 3.0
PINNED = ("fugal_subnet/head_v2.py", "fugal_subnet/head_odds.py", "fugal_subnet/head_eval.py",
          "fugal_subnet/exam_v5.py", "fugal_subnet/menu_state.py", "fugal_subnet/config.py")
NAMED = {"wide": 5.0, "narrow": 20.0, "boundary": 1.0}        # name -> lam


# ---- pure builders (the tests import these) ---------------------------------------------
def v4_builders():
    spec = importlib.util.spec_from_file_location(
        "make_v4_fixtures", os.path.join(REPO, "scripts", "make_v4_fixtures.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm(v):
    """The L2 norm of a vector, the same bits on every machine: np.linalg.norm goes through
    BLAS, whose kernel (and so its rounding) depends on the CPU, so the fixture heads' bytes
    differed between a laptop and a CI runner."""
    import math
    return math.sqrt(math.fsum(float(x) * float(x) for x in v.ravel()))


def _rows_to_norm(A, norms):
    """Each row of A scaled to the given L2 norm (a zero row stays zero)."""
    import numpy as np
    n = np.array([[_norm(r)] for r in A], dtype=np.float64)
    n[n == 0] = 1.0
    return A / n * np.asarray(norms, dtype=np.float64).reshape(-1, 1)


def thresholds():
    """The subnet's pinned threshold table (vendored fugal/head_odds.py, digest-checked)."""
    sys.path.insert(0, REPO)
    from fugal import head_odds
    return head_odds.thresholds()


def named_arrays(ids):
    """{name: (rows, {W1, b1, W2, b2}, lam)} for NAMED, on menu entry ids `ids`."""
    import numpy as np
    out = {}
    rs = np.random.RandomState(2101)
    rows = list(ids) + ["lab-off/not-on-the-menu@high"]
    W1 = _rows_to_norm(rs.standard_normal((64, 1024)), rs.uniform(0.5, 2.9, 64))
    b1 = rs.standard_normal(64) * 0.05
    W2 = _rows_to_norm(rs.standard_normal((len(rows), 64)), rs.uniform(0.5, 2.9, len(rows)))
    b2 = rs.standard_normal(len(rows)) * 0.8 + 0.5
    out["wide"] = (rows, dict(W1=W1.astype(np.float32), b1=b1.astype(np.float32),
                              W2=W2.astype(np.float32), b2=b2.astype(np.float32)), NAMED["wide"])

    rs = np.random.RandomState(2102)
    rows = list(ids)[::2]
    W1 = _rows_to_norm(rs.standard_normal((7, 1024)), rs.uniform(1.0, 2.99, 7))
    b1 = rs.standard_normal(7) * 0.02
    W2 = _rows_to_norm(rs.standard_normal((len(rows), 7)), rs.uniform(0.2, 2.99, len(rows)))
    b2 = rs.standard_normal(len(rows)) * 0.5 + 1.0
    out["narrow"] = (rows, dict(W1=W1, b1=b1, W2=W2, b2=b2), NAMED["narrow"])

    # Boundary: binary32 ties, a negative subnormal tie, and logits exactly on thresholds.
    rs = np.random.RandomState(2103)
    rows = list(ids)
    H = 16
    W1 = np.zeros((H, 1024))
    b1 = np.zeros(H)
    f32 = np.float32
    for j in range(H):
        base = float(f32(0.05 + 0.01 * j))
        ulp = float(np.spacing(f32(base)))
        kind = j % 4
        if kind == 0:                       # exactly a tie: rounds to even
            b1[j] = base + ulp / 2
        elif kind == 1:                     # a tie, nudged by one tiny weight
            b1[j] = base + ulp / 2
            W1[j, rs.randint(1024)] = 2.0 ** -48 * (1 if j % 8 == 1 else -1)
        elif kind == 2:                     # -2^-150: rounds to -0, ReLU gives 0
            b1[j] = -(2.0 ** -150)
        else:                               # an ordinary unit
            W1[j] = rs.standard_normal(1024)
            W1[j] *= 2.5 / _norm(W1[j])
            b1[j] = 0.01
    T = thresholds()
    W2 = np.zeros((len(rows), H))
    b2 = np.zeros(len(rows))
    for m in range(len(rows)):
        k = int(rs.randint(2000, 8000))
        if m % 3 == 0:                      # z exactly on a threshold whatever a is
            b2[m] = T[k]
        else:
            W2[m] = rs.standard_normal(H)
            W2[m] *= 2.0 / _norm(W2[m])
            b2[m] = T[k]
    out["boundary"] = (rows, dict(W1=W1, b1=b1, W2=W2, b2=b2), NAMED["boundary"])
    return out


def fuzz_arrays(ids, i):
    """(rows, arrays, lam) of fuzz head i: random width, dtype, rows, scales and lam."""
    import numpy as np
    rs = np.random.RandomState(3000 + i)
    H = int(rs.randint(1, 65))
    keep = sorted(rs.choice(len(ids), int(rs.randint(1, len(ids) + 1)), replace=False).tolist())
    rows = [ids[k] for k in keep]
    dt = np.float32 if i % 2 else np.float64
    W1 = _rows_to_norm(rs.standard_normal((H, 1024)), rs.uniform(0, CAP_HIDDEN * 0.999, H))
    W2 = _rows_to_norm(rs.standard_normal((len(rows), H)), rs.uniform(0, CAP_HIDDEN * 0.999, len(rows)))
    b1 = rs.standard_normal(H) * float(rs.choice([0.0, 0.01, 0.1, 1.0]))
    b2 = rs.standard_normal(len(rows)) * float(rs.choice([0.1, 1.0, 3.0]))
    lam = float(rs.choice([0.5, 1.0, 5.0, 20.0, 200.0]))
    return rows, dict(W1=W1.astype(dt), b1=b1.astype(dt), W2=W2.astype(dt), b2=b2.astype(dt)), lam


def head_npz(rows, arrays, lam, extra=None, drop=()):
    """A format-2 head file's bytes (the success contract's identity fields, head_format 2)."""
    import numpy as np
    B = v4_builders()
    z = {**arrays, "head_format": np.asarray(2, dtype=np.int64), "models": np.asarray(rows),
         "contract": np.asarray(B.CONTRACT), "profile_id": np.asarray(B.PROFILE_ID),
         "backbone_revision": np.asarray(B.REVISION),
         "provenance": np.asarray("make_head_v2_fixtures"), "lam": np.asarray(lam)}
    z.update(extra or {})
    for k in drop:
        z.pop(k)
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def refusal_cases(ids):
    """{name: head bytes}: heads the validators' loader refuses, and two it accepts."""
    import numpy as np
    rows, a, lam = named_arrays(ids)["narrow"]
    a = {k: np.array(v) for k, v in a.items()}

    def with_(key, value):
        b = dict(a)
        b[key] = value
        return b
    over = a["W1"].copy()
    over[0] = over[0] / _norm(over[0]) * (CAP_HIDDEN * (1 + 2.0 ** -20))
    at_cap = a["W1"].copy()
    at_cap[1] = 0.0
    at_cap[1, 5] = CAP_HIDDEN                       # norm exactly 3: allowed
    over2 = a["W2"].copy()
    over2[2] = over2[2] / _norm(over2[2]) * (CAP_HIDDEN + 0.01)
    return {
        "accept_at_cap": head_npz(rows, with_("W1", at_cap), lam),
        "accept_with_token_means": head_npz(rows, a, lam, extra={
            "mean_in_tokens": np.ones(len(rows)), "mean_out_tokens": np.ones(len(rows))}),
        "W1_row_over_cap": head_npz(rows, with_("W1", over), lam),
        "W2_row_over_cap": head_npz(rows, with_("W2", over2), lam),
        "both_formats": head_npz(rows, a, lam, extra={"W": np.zeros((len(rows), 1024), np.float32),
                                                      "b": np.zeros(len(rows), np.float32)}),
        "hidden_65": head_npz(rows, dict(a, W1=np.zeros((65, 1024)), b1=np.zeros(65),
                                         W2=np.zeros((len(rows), 65))), lam),
        "format_float": head_npz(rows, a, lam, extra={"head_format": np.asarray(2.0)}),
        "format_3": head_npz(rows, a, lam, extra={"head_format": np.asarray(3)}),
        "no_lam": head_npz(rows, a, lam, drop=("lam",)),
        "W1_float16": head_npz(rows, with_("W1", a["W1"].astype(np.float16)), lam),
        "b2_big_endian": head_npz(rows, with_("b2", a["b2"].astype(">f8")), lam),
        "W2_nan": head_npz(rows, with_("W2", np.where(np.arange(a["W2"].size).reshape(a["W2"].shape) == 3,
                                                       np.nan, a["W2"])), lam),
        "W2_wrong_rows": head_npz(rows, with_("W2", a["W2"][:-1]), lam),
        "extra_field": head_npz(rows, a, lam, extra={"notes": np.asarray("x")}),
    }


def all_heads(ids):
    """{name: (head bytes, lam)} for the named and fuzz heads."""
    out = {name: (head_npz(r, a, lam), lam) for name, (r, a, lam) in named_arrays(ids).items()}
    for i in range(FUZZ):
        r, a, lam = fuzz_arrays(ids, i)
        out[f"fuzz{i:02d}"] = (head_npz(r, a, lam), lam)
    return out


# ---- the child: the subnet's own functions ------------------------------------------------
def child(root, out_dir, commit, branch):
    sys.path.insert(0, root)
    import numpy as np
    from fugal_subnet import exam_v5, head_eval, head_odds, head_v2
    from fugal_subnet import menu_state as ms

    B = v4_builders()
    state = ms.seed_state(B.FIRST_EPOCH)
    raw = ms.canonical_json(state)
    ids = state.ids()
    H = B.hidden(N, HSEED)
    heads, cases = all_heads(ids), {}
    for name, (data, lam) in heads.items():
        head = head_eval.load_head_v4(data, v2_rules=True)
        assert head.mlp is not None and head_eval.head_format(data) == 2, name
        Q = H if not name.startswith("fuzz") else H[:FUZZ_Q]
        res = head_odds.picks_and_odds_v4(head, state, Q, lam=exam_v5.head_lam(head))
        picks = list(exam_v5.exam_picks(head, state, Q))
        assert picks == [p or "" for p in res.picks], name
        rows = head_odds.menu_rows(head.models, ids)
        have = [r for r in rows if r is not None]
        fast = head_v2.forward(head.mlp, Q, have)
        exact = head_v2.forward_exact(head.mlp, Q, have)
        assert np.array_equal(fast, exact), name
        cases[name] = {"sha256": hashlib.sha256(data).hexdigest(), "lam": lam,
                       "questions": int(Q.shape[0]), "odds": res.odds.tolist(), "picks": picks}
    refusals = {}
    for name, data in refusal_cases(ids).items():
        try:
            head_eval.load_head_v4(data, v2_rules=True)
            refusals[name] = {"sha256": hashlib.sha256(data).hexdigest(), "accepted": True}
        except ValueError as e:
            refusals[name] = {"sha256": hashlib.sha256(data).hexdigest(), "accepted": False,
                              "reason": str(e)}
        try:                                    # before the gate: format 2 is not a head
            head_eval.load_head_v4(data)
            refusals[name]["accepted_before_the_gate"] = True
        except ValueError:
            refusals[name]["accepted_before_the_gate"] = False
    doc = {"source": {"subnet_commit": commit, "branch": branch,
                      "pinned_sha256": {p: hashlib.sha256(open(os.path.join(root, p), "rb").read()).hexdigest()
                                        for p in PINNED}},
           "first_epoch": B.FIRST_EPOCH, "menu_sha256": ms.menu_hash(state), "entries": list(ids),
           "n": N, "hidden_seed": HSEED, "H_sha256": B.sha(H), "fuzz_questions": FUZZ_Q,
           "row_norm_cap_hidden": str(head_v2.ROW_NORM_CAP_HIDDEN),
           "row_norm_cap_linear": str(head_v2.ROW_NORM_CAP_LINEAR),
           "hidden_max": head_v2.HIDDEN_MAX, "heads": cases, "refusals": refusals}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=0, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out_dir, "menu_seed.json"), "wb") as f:
        f.write(raw)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python scripts/make_head_v2_fixtures.py",
                                 description=__doc__.split("\n")[1])
    ap.add_argument("--subnet", default=os.environ.get("FUGAL_SUBNET_DIR",
                                                       os.path.expanduser("~/fugal-v012")))
    ap.add_argument("--commit", default="release/v0.12.0", help="a commit or branch of the subnet")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--python", help="a python with the subnet's numpy (e.g. the subnet's "
                                     ".venv/bin/python); default: uv's cached numpy==2.2.6")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--root", help=argparse.SUPPRESS)
    ap.add_argument("--branch", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        return child(args.root, args.out, args.commit, args.branch)
    commit = subprocess.run(["git", "-C", args.subnet, "rev-parse", "--verify", args.commit + "^{commit}"],
                            capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", args.subnet, "archive", commit, "fugal_subnet"],
                                 capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as t:
            t.extractall(tmp, filter="data")
        runner = ([args.python] if args.python else
                  ["uv", "run", "--offline", "--no-project", "--python", "3.12", "--with",
                   "numpy==2.2.6", "python"])
        cmd = [*runner, "-I", os.path.abspath(__file__), "--child", "--root", tmp,
               "--out", os.path.abspath(args.out), "--commit", commit, "--branch", args.commit]
        subprocess.run(cmd, check=True, cwd=tmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
