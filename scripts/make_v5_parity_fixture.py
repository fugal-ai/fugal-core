#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
make_v5_parity_fixture.py — record why the champion follower's v5 parity failed on finney
(2026-12-04/05), as small numbers the tests read (tests/fixtures/v5/parity_2026-12.json).

    python scripts/make_v5_parity_fixture.py --data DIR --box-cache DIR --pool FILE

Inputs, all public except the box's own embeddings: the reveals of --epochs and the epochs
around them, the menus they name, the root's exam embeddings (`70/emb/<exam epoch>.bin`) and
the published heads (gs://fugal-reveals, $0), plus the parity cache the follower wrote on the
API box (its own embeddings of the pool's route texts, read-only copies) and the v5 pool file
it used. No head bytes and no embeddings are written: only which menu priced each exam, which
exam questions were remixed, how far the box's rows were from the root's, and for every pick
the box got wrong, both entries' exact utilities on the root's rows and on the box's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from fractions import Fraction

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from fugal import head_odds, menu_v4, reveal_v5, success_contract as success  # noqa: E402

GCS = "https://storage.googleapis.com/fugal-reveals"
OUT = os.path.join(REPO, "tests", "fixtures", "v5", "parity_2026-12.json")


def cached_get(data, key):
    path = os.path.join(data, key.replace("/", "_"))
    if not os.path.exists(path):
        with urllib.request.urlopen(f"{GCS}/{key}", timeout=120) as r:
            raw = r.read()
        with open(path, "wb") as f:
            f.write(raw)
    with open(path, "rb") as f:
        return f.read()


def frac(x):
    x = Fraction(x)
    return f"{x.numerator}/{x.denominator}"


def utilities(z, menu, h, lam):
    return {e: u for e, _, u in menu_v4.ranked(z["W"], z["b"], [str(m) for m in z["models"]],
                                               menu, h, lam=lam)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", required=True, help="a scratch directory for downloads")
    ap.add_argument("--box-cache", required=True, help="a copy of the box's parity cache")
    ap.add_argument("--pool", required=True, help="the v5 pool file the box used")
    ap.add_argument("--epochs", default="26800,26801,26802,26803,26808,26809,26810,26811")
    ap.add_argument("--menu-epochs", default="26788-26811")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.data, exist_ok=True)
    menus = menu_v4.MenuStore(os.path.join(a.data, "menus"), bucket="fugal-reveals", netuid=70)
    texts = reveal_v5.load_route_texts(a.pool)

    def reveal(e):
        return json.loads(cached_get(a.data, f"70/{menu_v4.epoch_id(e)}/reveal.json"))

    lo, hi = (int(x) for x in a.menu_epochs.split("-"))
    menu_rows = []
    for e in range(lo, hi + 1):
        try:
            r, nxt = reveal(e), reveal(e + 1)
        except OSError:
            continue
        costs = reveal_v5.costs_of(r)
        menu_rows.append({"epoch": e, "spec_epoch": r[reveal_v5.SPEC_KEY]["epoch"],
                          "own_menu_prices_the_exam": reveal_v5.menu_costs_nd(menus.for_reveal(r)) == costs,
                          "next_menu_prices_the_exam": reveal_v5.menu_costs_nd(menus.for_reveal(nxt)) == costs})

    out_reveals, noise_abs, noise_logit = [], [], []
    for e in (int(x) for x in a.epochs.split(",")):
        r = reveal(e)
        holder, picks, prompts, _ = reveal_v5.holder_picks(r, texts)
        spec = reveal_v5.spec_of(r)
        emb = reveal_v5.emb_hash(spec)
        qids, rows = reveal_v5.decode_exam_embeddings(
            cached_get(a.data, reveal_v5.emb_key(70, spec["epoch"])), emb)
        at = {q: i for i, q in enumerate(qids)}
        z = success.load_v4(cached_get(a.data, f"heads/70/{holder}.npz"))
        lam = menu_v4.head_lam_v5(z["lam"])
        menu = menus.for_reveal(reveal(reveal_v5.spec_menu_epoch(spec["epoch"])))
        remixed = reveal_v5.remixed(spec)
        checked = [(q, p) for q, p in picks if q in prompts]          # what the box embedded
        box_prompts = [prompts[q] for q, _ in checked]
        H = success.load_cache(os.path.join(a.box_cache, success.cache_key(box_prompts)[:32]
                                            + ".hidden.npz"), box_prompts)
        root_equal = 0
        for q, p in picks:
            if menu_v4.ranked(z["W"], z["b"], [str(m) for m in z["models"]], menu, rows[at[q]],
                              lam=lam)[0][0] == p:
                root_equal += 1
        wrong = []
        for i, (q, p) in enumerate(checked):
            h_root = rows[at[q]]
            if q not in remixed:
                noise_abs.append(float(np.max(np.abs(H[i].astype(np.float64) - h_root))))
                noise_logit.append(max(abs(head_odds.logit_exact(z["W"][j], z["b"][j], H[i])
                                           - head_odds.logit_exact(z["W"][j], z["b"][j], h_root))
                                       for j in range(len(z["models"]))))
            ub, ur = utilities(z, menu, H[i], lam), utilities(z, menu, h_root, lam)
            mine = max(ub, key=lambda k: (ub[k], -menu.ids().index(k)))
            if mine != p:
                wrong.append({"question_id": q, "remixed": q in remixed, "published": p, "box": mine,
                              "box_rows_max_abs_diff": float(np.max(np.abs(H[i].astype(np.float64) - h_root))),
                              "root_utilities": {k: frac(ur[k]) for k in (p, mine)},
                              "box_utilities": {k: frac(ub[k]) for k in (p, mine)}})
        out_reveals.append({"epoch": e, "spec_epoch": spec["epoch"], "holder": holder,
                            "exam_embeddings": emb, "exam_questions": len(picks),
                            "picks_equal_on_root_rows": root_equal,
                            "box_checked": len(checked),
                            "box_checked_remixed": sum(q in remixed for q, _ in checked),
                            "box_picks_equal": len(checked) - len(wrong), "box_wrong": wrong})
    doc = {"source": {"bucket": "gs://fugal-reveals", "netuid": 70,
                      "box": "the API box's follower parity cache (fugal-core 2cfd455), read-only copy",
                      "pool_sha256": hashlib.sha256(open(a.pool, "rb").read()).hexdigest()},
           "menus": menu_rows, "reveals": out_reveals,
           "unremixed_noise": {"questions": len(noise_abs), "max_abs_diff": max(noise_abs),
                               "max_logit_diff": max(noise_logit)}}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
