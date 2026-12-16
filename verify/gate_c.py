#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
gate_c.py — is a landed subnet head better than (a) the best single v2 model and (b) the
July head? Answered only from $0 data already published in v2 reveals, and only as far as
that data can answer it.

    python verify/gate_c.py --head artifacts/heads/<sha>.npz --reveals-dir DIR [--reveal URL ...]
        [--pool pool_v2.json.gz]                       # adds the exploration replay rows
        [--v1-reveals-dir DIR --v1-pool pool_v1.json]  # adds the July head on v1 data

WHAT EACH ROW IS (docs/EVALUATION.md, "Gate C", says why each is or is not comparable)

  single model m      exploration rows assigned m. Exploration is the subnet's only
                      unbiased sample: questions drawn from the pool at the v2 category mix,
                      models assigned by a nonce-keyed permutation the miners cannot steer.
                      Every miner answers the same (question, model) pairs each epoch; their
                      replicas are averaged into ONE unit per (epoch, question).
  candidate, scored   the candidate's own attested picks on every scored question of every
                      epoch it served (routing_decisions), graded by shared_grades. The scored
                      slice is drawn from the same pool at the same category mix, so this
                      and the single-model rows estimate the same population quantity.
                      Requires that verify_subnet_parity.py showed core picks == these picks.
  candidate, replay   (--pool) core's own picks on exploration questions, kept where the
                      assigned model equals the pick (Li et al. 2011 replay). Unbiased,
                      small: about 1 in |menu| exploration units survive.
  July head           routes over 17 models; the v2 menu has none of them, so on v2 data it
                      cannot be graded at all. With --v1-* it is replayed on v1 exploration
                      instead: a different pool and model menu, reported in its own block.

Cost is $/question at the PINNED protocol prices: exploration rows use the provider-reported
token counts, scored rows use the subnet's policy cost (prompt chars/4 in, the cell's
median completion tokens out). 95% intervals are percentile bootstraps over units.

$0: no worker calls; --pool / --v1-pool rows need local forward passes (the backbone).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fugal import subnet, success_contract as success, use_utf8  # noqa: E402

CHARS_PER_TOKEN = 4          # fugal_subnet/pricing.py: consensus convention for prompt tokens


# ---- data ----------------------------------------------------------------------
def read_reveals(sources, version):
    out = []
    for src in sources:
        reveal, _ = subnet.read_reveal(src)
        if int(reveal.get("protocol_version") or 1) != version:
            continue
        subnet.reveal_protocol(reveal)            # refuses reveals scored under other tables
        out.append(reveal)
    # One reveal per epoch: two validators publish the same epoch; keep the first seen.
    seen, uniq = set(), []
    for r in out:
        if r["epoch_id"] not in seen:
            seen.add(r["epoch_id"])
            uniq.append(r)
    return sorted(uniq, key=lambda r: r["epoch_id"])


def read_pool(path):
    if not path:
        return {}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        text = f.read()
    rows = [json.loads(line) for line in text.splitlines() if line.strip()] \
        if path.endswith(".jsonl") else json.loads(text)
    return {r["question_id"]: r["prompt"] for r in rows}


def exploration_units(reveals, prices):
    """{(epoch, qid): {"model", "acc", "cost", "replicas"}} from non-failed exploration rows,
    plus the count of failed rows dropped."""
    groups, failed = {}, 0
    for r in reveals:
        for e in r.get("exploration") or []:
            if e.get("failed"):
                failed += 1
                continue
            if e["model"] not in prices:
                continue
            pin, pout = prices[e["model"]]
            key = (r["epoch_id"], e["question_id"])
            g = groups.setdefault(key, {"model": e["model"], "c": [], "k": []})
            if g["model"] != e["model"]:          # never expected: one model per question
                raise ValueError(f"{key}: exploration assigned two models")
            g["c"].append(float(bool(e["correct"])))
            g["k"].append(int(e.get("prompt_tokens") or 0) * pin
                          + int(e.get("completion_tokens") or 0) * pout)
    units = {k: {"model": g["model"], "acc": float(np.mean(g["c"])), "cost": float(np.mean(g["k"])),
                 "replicas": len(g["c"])} for k, g in groups.items()}
    return units, failed


def scored_units(reveals, head_hash, prices):
    """The candidate's own attested picks, one unit per (epoch, scored question)."""
    units, failed, missing = [], 0, 0
    for r in reveals:
        uids = subnet.uids_for_hash(r, head_hash)
        if not uids:
            continue
        uid = uids[0]
        qids, prompts = subnet.scored_questions(r)
        grades = {(g["question_id"], g["model"]): g for g in r.get("shared_grades") or []}
        fails = set((r.get("failed") or {}).get(str(uid), []))
        for i, (qid, prompt) in enumerate(zip(qids, prompts, strict=True)):
            model = r["models"][int(r["routing_decisions"][str(uid)][i])]
            pin, pout = prices[model]
            tin = max(1, round(len(prompt or "") / CHARS_PER_TOKEN))
            cell = grades.get((qid, model))
            if qid in fails:
                failed += 1
                units.append({"acc": 0.0, "cost": tin * pin})
            elif cell is None or cell.get("grade") is None:
                missing += 1
            else:
                units.append({"acc": float(cell["grade"]),
                              "cost": tin * pin + float(cell.get("completion_tokens") or 0) * pout})
    return units, failed, missing


# ---- statistics -----------------------------------------------------------------
def boot(values, resamples, rng):
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return float("nan"), (float("nan"), float("nan"))
    idx = rng.integers(0, len(v), size=(resamples, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def boot_diff(a, b, resamples, rng):
    """mean(a) - mean(b), independent samples, percentile bootstrap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan"), (float("nan"), float("nan"))
    da = a[rng.integers(0, len(a), size=(resamples, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), size=(resamples, len(b)))].mean(1)
    d = da - db
    return float(a.mean() - b.mean()), (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def row(name, data, units, resamples, rng, note=""):
    acc, aci = boot([u["acc"] for u in units], resamples, rng)
    cost, cci = boot([u["cost"] for u in units], resamples, rng)
    return {"policy": name, "data": data, "n": len(units), "accuracy": acc, "accuracy_ci": aci,
            "usd_per_q": cost, "usd_per_q_ci": cci, "note": note}


def fmt(r):
    if not r["n"]:
        return f"  {r['policy']:<34} {r['data']:<16} {0:>5}   {'-':^21}  {'-':^28}  {r['note']}"
    a, (alo, ahi) = r["accuracy"], r["accuracy_ci"]
    c, (clo, chi) = r["usd_per_q"], r["usd_per_q_ci"]
    return (f"  {r['policy']:<34} {r['data']:<16} {r['n']:>5}   {a:6.1%} [{alo:5.1%},{ahi:6.1%}]  "
            f"${c:.5f} [{clo:.5f},{chi:.5f}]  {r['note']}")


# ---- policies that need embeddings --------------------------------------------------
def candidate_picks(head_path, prompts, embed):
    head, _ = subnet.serving_head(head_path)
    H = embed(prompts)
    order = success.rank(success.predictions(head.W, head.b, H), head.mean_cost, head.lam)
    return [head.models[i] for i in order[:, 0]]


def july_picks(july_path, prompts, model_dir, cache_dir):
    """The legacy head exactly as router.Fugal.route() serves it: raw 'role: content'
    transcript under ROUTER_SYSTEM_PROMPT, mean-pooled, L2-normalised, argmax p - lam*cost."""
    from fugal import router
    head = router.load_head(july_path, router.load_prices(router.PRICES)[0])
    key = success.digest({"legacy": july_path and os.path.basename(july_path), "q": prompts})
    path = os.path.join(cache_dir, "legacy-" + key[:32] + ".hidden.npz") if cache_dir else None
    if path and os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            H = z["H"]
    else:
        fr = router.FugalRouter(model_dir or subnet.default_backbone())
        H = []
        for q in prompts:
            msgs = [{"role": "system", "content": router.ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": q}]
            h = fr.hidden(msgs).float().cpu().numpy()
            H.append(h / max(np.linalg.norm(h), 1e-8))
        H = np.asarray(H)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(path, H=H)
    p = 1 / (1 + np.exp(-(H @ head.W.T + head.b)))
    return [head.models[i] for i in np.argmax(p - head.lam * head.mean_cost, axis=1)], head


def replay(units, prompts_by_qid, picks_by_qid):
    return [u for (e, q), u in units.items() if q in picks_by_qid and picks_by_qid[q] == u["model"]]


# ---- main -----------------------------------------------------------------------
def collect(files, dirs):
    out = list(files or [])
    for d in dirs or []:
        out += sorted(set(glob.glob(os.path.join(d, "*.json")))
                      | set(glob.glob(os.path.join(d, "*", "reveal.json"))))
    return out


def main():
    use_utf8()
    ap = argparse.ArgumentParser(prog="python verify/gate_c.py", description="Gate C, $0.")
    ap.add_argument("--head", required=True, help="candidate subnet head (.npz)")
    ap.add_argument("--reveal", action="append")
    ap.add_argument("--reveals-dir", action="append")
    ap.add_argument("--pool", help="v2 pool export (question_id, prompt) for the replay rows")
    ap.add_argument("--july", default=os.path.join(REPO, "data", "router_head.npz"))
    ap.add_argument("--v1-reveal", action="append")
    ap.add_argument("--v1-reveals-dir", action="append")
    ap.add_argument("--v1-pool", help="v1 pool export, for the July head on v1 exploration")
    ap.add_argument("--model", help="backbone dir")
    ap.add_argument("--cache", default=subnet.default_parity_cache(REPO))
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write the table here")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    with open(args.head, "rb") as f:
        data = f.read()
    head_hash = subnet.sha256_bytes(data)
    z = subnet.load_head_bytes(data)
    version = subnet.protocol_of(z)
    prices = subnet.price_table(version)
    reveals = read_reveals(collect(args.reveal, args.reveals_dir), version)
    if not reveals:
        sys.exit(f"no protocol-v{version} reveals given")
    epochs = f"{reveals[0]['epoch_id']}..{reveals[-1]['epoch_id']}"
    print(f"\n  gate C — candidate {head_hash[:16]} (protocol v{version}), "
          f"{len(reveals)} epoch(s) {epochs}, $0\n")

    rows, notes = [], []
    units, failed_explore = exploration_units(reveals, prices)
    by_model = {}
    for u in units.values():
        by_model.setdefault(u["model"], []).append(u)
    singles = [row(m, "exploration", by_model.get(m, []), args.resamples, rng)
               for m in subnet.menu(version)]
    cand, cfail, cmiss = scored_units(reveals, head_hash, prices)
    served = [r["epoch_id"] for r in reveals if subnet.uids_for_hash(r, head_hash)]
    cand_row = row("CANDIDATE (own attested picks)", "scored slices", cand, args.resamples, rng,
                   f"{len(served)} epoch(s); {cfail} failed calls counted wrong; "
                   f"{cmiss} ungraded skipped")
    rows.append(cand_row)
    if args.pool:
        pool = read_pool(args.pool)
        qids = sorted({q for (_, q) in units if q in pool})
        lost = len({q for (_, q) in units}) - len(qids)
        picks = dict(zip(qids, candidate_picks(args.head, [pool[q] for q in qids],
                                               subnet.Embedder(args.model, args.cache or None)),
                         strict=True))
        rows.append(row("CANDIDATE (core picks, replay)", "exploration",
                        replay(units, pool, picks), args.resamples, rng,
                        f"{lost} exploration question(s) absent from --pool"))
    rows += singles
    graded = [s for s in singles if s["n"]]
    best = max(graded, key=lambda s: (s["accuracy"], -s["usd_per_q"])) if graded else None

    july_models = []
    try:
        from fugal import router
        july_models = router.load_head(args.july, router.load_prices(router.PRICES)[0]).models
    except SystemExit as e:
        notes.append(f"July head not loadable: {e}")
    overlap = sorted(set(july_models) & set(subnet.menu(version)))
    rows.append({"policy": "JULY HEAD (data/router_head.npz)", "data": "v2 data", "n": 0,
                 "note": f"not measurable: {len(overlap)}/{len(july_models)} of its models are on "
                         f"the v{version} menu"})

    print(f"  {'policy':<34} {'data':<16} {'n':>5}   {'accuracy [95% CI]':^21}  "
          f"{'$/question [95% CI]':^28}")
    for r in rows:
        print(fmt(r))
    print(f"\n  exploration: {len(units)} unit(s) from "
          f"{sum(u['replicas'] for u in units.values())} non-failed row(s); "
          f"{failed_explore} failed row(s) dropped")

    verdict = {}
    if best and cand:
        d, (lo, hi) = boot_diff([u["acc"] for u in cand], [u["acc"] for u in by_model[best["policy"]]],
                                args.resamples, rng)
        verdict = {"best_single": best["policy"], "accuracy_diff": d, "accuracy_diff_ci": [lo, hi],
                   "cost_ratio": cand_row["usd_per_q"] / best["usd_per_q"] if best["usd_per_q"] else None}
        print(f"\n  (a) candidate minus best single model in hindsight ({best['policy']}, "
              f"n={best['n']}): {d:+.1%} accuracy [95% CI {lo:+.1%}, {hi:+.1%}], at "
              f"{verdict['cost_ratio']:.2f}x its $/question")
        if lo > 0:
            print("      -> the candidate is more accurate than the best single model at 95%.")
        elif hi < 0:
            print("      -> the candidate is LESS accurate than the best single model at 95%.")
        else:
            print("      -> NOT RESOLVED: the interval spans zero. More epochs of exploration "
                  "are needed; this is not a tie and not a win.")
        print("      Hindsight best flatters the single model (chosen on these same rows).")
    else:
        print("\n  (a) not computed: " + ("the candidate served no given epoch" if not cand
                                         else "no exploration data"))

    print(f"  (b) July head: not measurable on v{version} data ({len(overlap)} shared models).")
    v1_sources = collect(args.v1_reveal, args.v1_reveals_dir)
    if v1_sources and args.v1_pool and july_models:
        v1 = read_reveals(v1_sources, 1)
        v1_prices = subnet.price_table(1)
        u1, f1 = exploration_units(v1, v1_prices)
        pool1 = read_pool(args.v1_pool)
        q1 = sorted({q for (_, q) in u1 if q in pool1})
        jp, _ = july_picks(args.july, [pool1[q] for q in q1], args.model, args.cache or None)
        picks1 = dict(zip(q1, jp, strict=True))
        print(f"\n  July head on v1 data ({len(v1)} epoch(s), v1 menu and pool; NOT comparable "
              f"with the rows above — different questions, models and prices):")
        jrow = row("JULY HEAD (replay)", "v1 exploration", replay(u1, pool1, picks1),
                   args.resamples, rng, f"{len({q for _, q in u1}) - len(q1)} question(s) not in pool")
        by1 = {}
        for u in u1.values():
            by1.setdefault(u["model"], []).append(u)
        r1 = [jrow] + [row(m, "v1 exploration", by1.get(m, []), args.resamples, rng)
                       for m in subnet.menu(1)]
        for r in r1:
            print(fmt(r))
        rows += r1
    else:
        print("      (pass --v1-reveals-dir and --v1-pool to replay it on v1 exploration data)")

    print("\n  Cannot be measured at $0: product conditions the benchmark does not share — the "
          "house WORKER_SYSTEM_PROMPT,\n  no pinned `reasoning` setting, live (not pinned) "
          "prices, and real user traffic. See docs/EVALUATION.md.")
    for n in notes:
        print(f"  ! {n}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"candidate": head_hash, "epochs": [r["epoch_id"] for r in reveals],
                       "rows": rows, "verdict": verdict}, f, indent=1)


if __name__ == "__main__":
    main()
