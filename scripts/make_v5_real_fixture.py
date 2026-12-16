#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
make_v5_real_fixture.py — record fugal-subnet's own v5 picks on REAL published inputs, so the
product's v5 reader and pick are tested against live finney data, not only a synthetic epoch.

    python scripts/make_v5_real_fixture.py --subnet ~/fugal-subnet --commit origin/main \\
        --python ~/fugal-subnet/.venv/bin/python --embeddings <pinned pool_v5 .npz>

Inputs, all public (gs://fugal-reveals): the reveal of --epoch (trimmed to the v5 fields the
product reads), the menu source its `menu` field names, a published head (--head), and the
first --n questions of that reveal's exam spec with their rows of the pinned v5 embeddings
(config.EMBEDDINGS_V5_SHA256; the rows of route_text the subnet picks on). The subnet's
`exam_v5.exam_picks` then picks for that head with its `lam` set to each of --lams, on the
menu rebuilt by the subnet's own `menu_publish.menu_from_field`. As make_v5_fixtures.py, the
subnet's package at --commit runs in a child process; nothing of it is imported here.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "tests", "fixtures", "v5", "real")
GCS = "https://storage.googleapis.com/fugal-reveals"
KEEP = ("epoch_id", "protocol_version", "menu", "seat_v5", "exam_spec_v5", "exam_costs_v5",
        "head_hashes", "heads_v5")


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def child(root, out, commit, branch, emb_path, n, lams):
    sys.path.insert(0, root)
    import numpy as np

    from fugal_subnet import config, exam_v5, menu_publish
    from fugal_subnet.embeddings_file import Embeddings
    from fugal_subnet.head_eval import load_head_v4

    with gzip.open(os.path.join(out, "reveal.json.gz")) as f:
        reveal = json.load(f)
    src = reveal["menu"]["source"]["hash"]
    with open(os.path.join(out, f"menu-{src[:16]}.json"), "rb") as f:
        src_raw = f.read()
    state = menu_publish.menu_from_field(reveal["menu"], reveal["epoch_id"],
                                         lambda h: src_raw if h == src else None)
    qids = json.loads(reveal["exam_spec_v5"]["spec"])["questions"][:n]
    H = Embeddings.load(emb_path, config.EMBEDDINGS_V5_SHA256).aligned(qids)
    np.savez(os.path.join(out, "hidden.npz"), question_ids=np.asarray(qids), H=H)
    with open(os.path.join(out, "head.npz"), "rb") as f:
        data = f.read()
    picks = {}
    for lam in lams:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d["lam"] = np.asarray(float(lam), dtype=np.float64)
        buf = io.BytesIO()
        np.savez(buf, **d)
        picks[lam] = list(exam_v5.exam_picks(load_head_v4(buf.getvalue()), state, H))
    doc = {"source": {"subnet_commit": commit, "branch": branch},
           "epoch_id": reveal["epoch_id"], "menu_hash": reveal["menu"]["hash"],
           "menu_source": src, "head_sha256": hashlib.sha256(data).hexdigest(),
           "embeddings_sha256": config.EMBEDDINGS_V5_SHA256, "question_ids": qids,
           "picks": picks}
    with open(os.path.join(out, "picks.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=0, sort_keys=True)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(prog="python scripts/make_v5_real_fixture.py",
                                 description=__doc__.split("\n")[1])
    ap.add_argument("--subnet", default=os.environ.get("FUGAL_SUBNET_DIR",
                                                       os.path.expanduser("~/fugal-subnet")))
    ap.add_argument("--commit", default="origin/main")
    ap.add_argument("--python", required=True, help="a python with the subnet's pinned numpy")
    ap.add_argument("--embeddings", required=True, help="the pinned v5 embeddings file")
    ap.add_argument("--epoch", default="e00026643")
    ap.add_argument("--head", default="5d114f91ebe5dd8cdfb6347558422b49df16eae23014d2e33d59c770b88bd72e")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--lams", default="0.1,1,20,300,10000")
    ap.add_argument("--netuid", type=int, default=70)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--root", help=argparse.SUPPRESS)
    ap.add_argument("--branch", help=argparse.SUPPRESS)
    a = ap.parse_args()
    lams = a.lams.split(",")
    if a.child:
        return child(a.root, a.out, a.commit, a.branch, a.embeddings, a.n, lams)
    os.makedirs(a.out, exist_ok=True)
    reveal = json.loads(fetch(f"{GCS}/{a.netuid}/{a.epoch}/reveal.json"))
    trimmed = json.dumps({k: reveal[k] for k in KEEP}, sort_keys=True).encode()
    with open(os.path.join(a.out, "reveal.json.gz"), "wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as g:
            g.write(trimmed)
    src = reveal["menu"]["source"]["hash"]
    raw = fetch(f"{GCS}/{a.netuid}/menus/{src}.json")
    if hashlib.sha256(raw).hexdigest() != src:
        raise SystemExit("the menu source does not hash to its name")
    with open(os.path.join(a.out, f"menu-{src[:16]}.json"), "wb") as f:
        f.write(raw)
    head = fetch(f"{GCS}/heads/{a.netuid}/{a.head}.npz")
    if hashlib.sha256(head).hexdigest() != a.head:
        raise SystemExit("the head does not hash to its name")
    with open(os.path.join(a.out, "head.npz"), "wb") as f:
        f.write(head)
    commit = subprocess.run(["git", "-C", a.subnet, "rev-parse", "--verify", a.commit + "^{commit}"],
                            capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "-C", a.subnet, "archive", commit, "fugal_subnet"],
                                 capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as t:
            t.extractall(tmp, filter="data")
        subprocess.run([a.python, "-I", os.path.abspath(__file__), "--child", "--root", tmp,
                        "--python", a.python,
                        "--out", os.path.abspath(a.out), "--commit", commit, "--branch", a.commit,
                        "--embeddings", os.path.abspath(a.embeddings), "--n", str(a.n),
                        "--lams", a.lams], check=True, cwd=tmp)


if __name__ == "__main__":
    sys.exit(main())
