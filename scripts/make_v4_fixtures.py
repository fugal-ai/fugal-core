#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
make_v4_fixtures.py — build tests/fixtures/v4/ from the subnet's own protocol v4 code.

    python scripts/make_v4_fixtures.py [--subnet ~/fugal-subnet] [--commit v4/int]
    python scripts/make_v4_fixtures.py --rehearsal DIR     # also: reveals from rehearsal_v4.py

The product re-implements the subnet's v4 pick (fugal/menu_v4.py) instead of vendoring it:
the subnet's `picks_v4.challenge_picks` (the seat holder's picks a validator computes and
publishes as `picks_v4.holder_picks`) runs `head_odds.picks_and_odds_v4` on a
`menu_state.MenuState` (a ~2,500-line consensus state machine) and a `head_eval.HeadArtifact`,
so a verbatim copy cannot run here. These fixtures are the evidence that the two are equal:
the subnet's functions, at a named commit, run on menus, heads and embeddings that the tests
rebuild byte for byte, and the tests compare every pick, every odds cell and every published
holder-pick document.

How it runs (nothing is installed into either repository, nothing is paid, and `uv` runs
offline from its cache):

  1. `git archive <commit> fugal_subnet` from the subnet checkout into a temp directory;
  2. that directory's modules run in a throwaway environment,
     `uv run --offline --no-project --python 3.12 --with numpy==2.2.6 python -I THIS --child ...`
     (the subnet's pinned numpy; menu_state, head_odds, head_eval, picks_v4 and their imports
     need nothing else);
  3. the child writes tests/fixtures/v4/{SOURCE.json, menu_seed.json, cases.json}.

With --rehearsal DIR (a directory `python scripts/rehearsal_v4.py --keep DIR` left, run from
the same subnet commit), it also copies, from its flip run and its seat-take run, the root's
reveals trimmed to the fields the product reads, the menus they were carried from, the seat
holders' heads and the pool's question ids (the run's embeddings are `RandomState(0)` draws over them, which
the tests regenerate), into tests/fixtures/v4/rehearsal/. Those are reveals the subnet's
shipped validator loop wrote, with the holder's picks it published.

The builders below are pure (json + numpy.random.RandomState, whose streams NumPy keeps
fixed), and the tests import them: the fixtures store hashes and results, not arrays.
Re-run after the subnet changes the files listed in PINNED; the tests say when the pinned
commit's files no longer match (when a subnet checkout is present).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "tests", "fixtures", "v4")
FIRST_EPOCH = 30_000                    # an arbitrary v4 epoch index for the fixtures
PROVISIONAL = 2**53 - 1                 # menu_state.PROVISIONAL
PINNED = ("fugal_subnet/head_odds.py", "fugal_subnet/menu_state.py",
          "fugal_subnet/head_eval.py", "fugal_subnet/menu_rules.py",
          "fugal_subnet/picks_v4.py", "fugal_subnet/menu_publish.py",
          "fugal_subnet/reveal_sync.py", "fugal_subnet/routing_data/menu_v4_seed.json")

# The success-contract constants a head must carry (fugal/success_contract.py, unchanged).
CONTRACT = "fugal-success-v1"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

# Entries that join the seed from proposals (menu_state.apply_joins), as provisional
# entries: (model, reasoning, hosts, quantization, price_in, price_out, proposer, coldkey).
# Cheap, so a head with rows for them would pick them if a pick could.
JOINS = (
    ("lab-new/alpha", ("effort", "high"), ("host-x",), "unknown", 40_000, 160_000, "5Fprop-a", "5Fcold-a"),
    ("lab-new/beta", ("enabled", True), ("host-y/fp8", "host-z/fp8"), "fp8", 20_000, 80_000, "5Fprop-b", "5Fcold-b"),
    ("lab-new/gamma", ("effort", "low"), ("host-x",), "unknown", 10_000, 30_000, "5Fprop-c", "5Fcold-c"),
)


# ---- pure builders (the tests import these) ---------------------------------------------
def canonical(doc) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def join_id(model, reasoning):
    return f"{model}@{reasoning[1]}" if reasoning[0] == "effort" else model


def proposal_hash(model) -> str:
    return hashlib.sha256(f"proposal:{model}".encode()).hexdigest()


def with_joins(doc):
    """menu_state.apply_joins(base, JOINS) on the document: each joins as a provisional
    entry at revision 1, priced at its listed price and the lower medians of the full
    entries' call means, with its provisional record; serial + 1."""
    doc = json.loads(canonical(doc))
    full = [e for e in doc["entries"] if e["scored_from"] != PROVISIONAL] or doc["entries"]
    ins, outs = sorted(e["mean_in"] for e in full), sorted(e["mean_out"] for e in full)
    mean_in, mean_out = ins[(len(ins) - 1) // 2], outs[(len(outs) - 1) // 2]
    for model, reasoning, hosts, quant, p_in, p_out, proposer, coldkey in JOINS:
        eid = join_id(model, reasoning)
        doc["entries"].append({
            "id": eid, "rev": 1, "model": model, "reasoning": {reasoning[0]: reasoning[1]},
            "max_tokens": 32000, "provider": {"order": list(hosts), "allow_fallbacks": False},
            "quantization": quant, "price_in": p_in, "price_out": p_out, "mean_in": mean_in,
            "mean_out": mean_out, "token_pairs": 0, "joined_epoch": doc["epoch"],
            "scored_from": PROVISIONAL, "measured_rate": 5000, "proposer": proposer,
            "explore_pairs": 0})
        doc["provisional"].append({"id": eid, "proposal": proposal_hash(model),
                                   "proposer": proposer, "coldkey": coldkey})
        doc["retired"].pop(eid, None)
    doc["entries"].sort(key=lambda e: e["id"])
    doc["provisional"].sort(key=lambda r: r["id"])
    doc["serial"] += 1
    return doc


def menu_variants(seed_doc):
    """[(name, canonical bytes)]: the seed and variants that exercise what a pick reads."""
    import numpy as np
    out = [("seed", canonical(seed_doc))]
    rs = np.random.RandomState(4)

    doc = json.loads(canonical(seed_doc))
    for i, e in enumerate(doc["entries"]):
        if i % 2:
            e.pop("pick", None)                     # priced at the call means
    out.append(("half_without_pick", canonical(doc)))

    doc = json.loads(canonical(seed_doc))
    keep = sorted(rs.choice(len(doc["entries"]), 12, replace=False).tolist())
    doc["entries"] = [doc["entries"][i] for i in keep]
    out.append(("twelve_entries", canonical(doc)))

    doc = json.loads(canonical(seed_doc))
    for e in doc["entries"]:
        e["price_in"] = int(e["price_in"] * int(rs.randint(1, 9)) // 4) + 1
        e["price_out"] = int(e["price_out"] * int(rs.randint(1, 9)) // 4) + 1
        if "pick" in e:
            e["pick"]["mean_out"] = int(e["pick"]["mean_out"] * int(rs.randint(1, 13)) // 6)
    doc["epoch"] += 7
    out.append(("repriced", canonical(doc)))

    doc = json.loads(canonical(seed_doc))
    a, b = doc["entries"][3], doc["entries"][4]            # equal costs: a tie unless odds differ
    for k in ("price_in", "price_out", "mean_in", "mean_out"):
        b[k] = a[k]
    if "pick" in a:
        b["pick"] = json.loads(json.dumps(a["pick"]))
    else:
        b.pop("pick", None)
    out.append(("tied_costs", canonical(doc)))

    joined = with_joins(seed_doc)
    out.append(("joined", canonical(joined)))

    doc = json.loads(canonical(joined))                  # the first joined entry made full
    first = JOINS[0]
    eid = join_id(first[0], first[1])
    for e in doc["entries"]:
        if e["id"] == eid:
            e.update(scored_from=doc["epoch"] + 2, measured_rate=6200, token_pairs=40)
    doc["provisional"] = [r for r in doc["provisional"] if r["id"] != eid]
    doc["epoch"] += 2
    doc["serial"] += 1
    out.append(("joined_one_full", canonical(doc)))

    doc = json.loads(canonical(seed_doc))                # two entries retired
    gone = [doc["entries"][i]["id"] for i in (2, 30)]
    doc["entries"] = [e for e in doc["entries"] if e["id"] not in gone]
    for g, reason in zip(gone, ("failing", "price_ceiling"), strict=True):
        doc["retired"][g] = {"epoch": doc["epoch"], "reason": reason,
                             "cooldown_until": doc["epoch"] + 48}
    doc["epoch"] += 1
    doc["serial"] += 1
    out.append(("retired_two", canonical(doc)))
    return out


def head_rows(menu_ids, kind, seed):
    """The ids a fixture head carries rows for, in the head's own (shuffled) order."""
    import numpy as np
    rs = np.random.RandomState(seed)
    ids = list(menu_ids)
    if kind == "all":
        rows = ids[:]
    elif kind == "missing":                        # entries on the menu with no row
        rows = [ids[i] for i in sorted(rs.choice(len(ids), max(1, len(ids) * 2 // 3), replace=False))]
    elif kind == "extra":                          # rows for ids that are not on the menu
        rows = ids[:] + [f"lab/not-on-menu-{i}@high" for i in range(min(8, 72 - len(ids)))]
    elif kind == "few":
        rows = [ids[i] for i in sorted(rs.choice(len(ids), 3, replace=False))] + ["lab/gone@low"]
    else:
        raise ValueError(kind)
    rs.shuffle(rows)
    return rows


def head_arrays(rows, seed, scale=1.0, tie=None, dtype="f4", boost=()):
    """(W, b) for these rows, float32 or float64; `tie` = two ids whose rows are made
    identical; `boost` = ids whose rows are made to have the best odds of all."""
    import numpy as np
    rs = np.random.RandomState(seed)
    W = rs.standard_normal((len(rows), 1024)) * scale
    b = rs.uniform(-1.5, 1.5, len(rows))
    if dtype == "f4":
        W, b = W.astype(np.float32), b.astype(np.float32)
    if tie:                       # two identical rows with the best odds: only the order decides
        i, j = rows.index(tie[0]), rows.index(tie[1])
        b[i] = 5.0
        W[j], b[j] = W[i], b[i]
    for eid in boost:
        if eid in rows:
            b[rows.index(eid)] = 8.0
    return W, b


def head_npz(rows, W, b, means=False):
    import numpy as np
    z = {"W": W, "b": b, "models": np.asarray(rows), "contract": np.asarray(CONTRACT),
         "profile_id": np.asarray(PROFILE_ID), "backbone_revision": np.asarray(REVISION),
         "provenance": np.asarray("make_v4_fixtures"), "lam": np.asarray(0.5)}
    if means:
        z["mean_in_tokens"] = np.full(len(rows), 100.0)
        z["mean_out_tokens"] = np.full(len(rows), 50.0)
        z["cost_profile_id"] = np.asarray("0" * 64)
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def hidden(n, seed):
    """n unit-norm float32 embeddings."""
    import numpy as np
    H = np.random.RandomState(seed).standard_normal((n, 1024))
    return (H / np.linalg.norm(H, axis=1, keepdims=True)).astype(np.float32)


def sha(a) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# (menu variant, head row kind, head seed, W scale, lambda, questions, hidden seed, tie,
#  dtype, boost the joined entries)
CASES = [
    ("seed", "all", 11, 1.5, None, 96, 101, False, "f4", False),
    ("seed", "extra", 12, 3.0, None, 96, 102, False, "f8", False),
    ("half_without_pick", "missing", 13, 1.0, None, 96, 103, False, "f4", False),
    ("twelve_entries", "all", 14, 2.0, None, 64, 104, False, "f8", False),
    ("repriced", "few", 15, 1.0, "5/2", 64, 105, False, "f4", False),
    ("repriced", "all", 16, 0.5, 0, 48, 106, False, "f8", False),
    ("tied_costs", "all", 17, 0.05, None, 64, 107, True, "f4", False),
    ("seed", "missing", 18, 2.0, "1/3", 64, 108, False, "f4", False),
    ("seed", "all", 19, 0.25, 20, 64, 109, False, "f8", False),
    ("joined", "all", 20, 1.0, None, 128, 110, False, "f4", True),
    ("joined", "all", 21, 0.02, None, 96, 111, False, "f8", False),
    ("joined", "missing", 22, 1.5, "1/2", 96, 112, False, "f4", True),
    ("joined_one_full", "all", 23, 1.0, None, 128, 113, False, "f4", True),
    ("joined_one_full", "extra", 24, 0.5, None, 96, 114, False, "f8", True),
    ("retired_two", "all", 25, 1.0, None, 96, 115, False, "f4", False),
    ("retired_two", "few", 26, 2.0, None, 64, 116, False, "f8", False),
]

# PROFILE_ID is the contract's; computed the contract's way so this file needs no import.
PROFILE = {
    "version": "qwen3-success-2048-v1", "model": "Qwen/Qwen3-0.6B",
    "model_revision": REVISION, "tokenizer_revision": REVISION,
    "system_prompt": ("You are a routing model. Given a question, your hidden state will be used to "
                      "predict which language model can best answer it. Read the question carefully."),
    "format": "system: {system}\nuser: {question}",
    "max_length": 2048, "truncation_side": "right", "padding_side": "right",
    "pooling": "attention-mask-mean-l2", "device": "cpu", "dtype": "float32",
}
PROFILE_ID = hashlib.sha256(json.dumps(PROFILE, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()


def case_inputs(menus, case):
    """Everything a case needs, rebuilt from the builders: (menu bytes, rows, W, b, H, lam)."""
    from fractions import Fraction
    variant, kind, seed, scale, lam, n, hseed, tie, dtype, boost = case
    raw = menus[variant]
    entries = json.loads(raw)["entries"]
    ids = [e["id"] for e in entries]
    provisional = [join_id(m, r) for m, r, *_ in JOINS]
    rows = head_rows(ids, kind, seed)
    W, b = head_arrays(rows, seed, scale, tie=(ids[3], ids[4]) if tie else None, dtype=dtype,
                       boost=provisional if boost else ())
    return raw, rows, W, b, hidden(n, hseed), (None if lam is None else Fraction(lam))


def acceptance_cases():
    """[(name, arrays)] for the v4 head acceptance: the subnet's verdict is recorded."""
    import numpy as np
    base = lambda n=3: {"W": np.zeros((n, 1024), np.float32), "b": np.zeros(n, np.float32),  # noqa: E731
                        "models": np.asarray([f"lab/m{i}@high" for i in range(n)]),
                        "contract": np.asarray(CONTRACT), "profile_id": np.asarray(PROFILE_ID),
                        "backbone_revision": np.asarray(REVISION),
                        "provenance": np.asarray("x"), "lam": np.asarray(1.0)}
    out = [("minimal", base()), ("72_rows", base(72)), ("73_rows", base(73))]
    z = base()
    z.update(mean_in_tokens=np.ones(3), mean_out_tokens=np.ones(3), cost_profile_id=np.asarray("a" * 64))
    out.append(("with_v3_fields", z))
    z = base()
    z["cost_profile_id"] = np.asarray("A" * 64)
    out.append(("bad_cost_profile", z))
    z = base()
    z["mean_in_tokens"] = -np.ones(3)
    out.append(("negative_means", z))
    z = base()
    z["context"] = np.asarray("standalone")
    out.append(("unknown_field", z))
    z = base()
    del z["lam"]
    out.append(("no_lam", z))
    z = base()
    z["W"] = np.full((3, 1024), 1e6 + 1, np.float64)
    out.append(("over_bound", z))
    z = base()
    z["W"] = np.full((3, 1024), 1e6, np.float64)
    out.append(("at_bound", z))
    z = base()
    z["models"] = np.asarray(["a", "a", "b"])
    out.append(("duplicate_ids", z))
    z = base()
    z["provenance"] = np.asarray(" ")
    out.append(("blank_provenance", z))
    z = base()
    z["W"], z["b"] = np.zeros((3, 1024), np.float64), np.zeros(3, np.float64)
    out.append(("float64", z))
    z = base()
    z["b"] = np.zeros(3, np.float64)
    out.append(("float32_W_float64_b", z))
    z = base()
    z["W"] = np.zeros((3, 1024), np.float16)
    out.append(("float16_W", z))
    z = base()
    z["b"] = np.zeros(3, np.float16)
    out.append(("float16_b", z))
    z = base()
    z["W"] = np.zeros((3, 1024), ">f4")
    out.append(("big_endian_W", z))
    z = base()
    z["b"] = np.zeros(3, ">f8")
    out.append(("big_endian_b", z))
    z = base()
    z["W"] = np.zeros((3, 1024), np.int32)
    out.append(("integer_W", z))
    z = base()
    z["W"] = np.full((3, 1024), np.nan, np.float32)
    out.append(("nan_W", z))
    return out


# ---- the child: runs inside the subnet's code ---------------------------------------------
def child(root, out_dir, commit, branch):
    sys.path.insert(0, root)

    import numpy as np

    from fugal_subnet import head_eval, head_odds, picks_v4
    from fugal_subnet import menu_state as ms

    seed_raw = ms.canonical_json(ms.seed_state(FIRST_EPOCH))
    seed_doc = json.loads(seed_raw)
    menus, menu_rows = {}, []
    for name, raw in menu_variants(seed_doc):
        state = ms.from_json(raw)                       # the subnet's strict reader accepts it
        assert ms.canonical_json(state) == raw, name
        menus[name] = raw
        menu_rows.append({
            "name": name, "sha256": ms.menu_hash(state), "epoch": state.epoch,
            "ids": list(state.ids()),
            "full": [e.id for e in state.entries if ms.is_full(e)],
            "pick_costs": {k: f"{v.numerator}/{v.denominator}" for k, v in ms.pick_costs(state).items()},
            "call_costs": {k: f"{v.numerator}/{v.denominator}" for k, v in ms.costs(state).items()},
            "requests": {e: ms.request_for(state, e) for e in state.ids()},
        })
    # The joined variant is exactly what the subnet's own join step makes of the seed.
    joins = [ms.NewEntry(request=ms.Request(id=join_id(m, r), rev=1, model=m, reasoning=r,
                                            max_tokens=32000, provider_order=tuple(hosts),
                                            quantization=q),
                         price_in=pi, price_out=po, proposal=proposal_hash(m), proposer=p, coldkey=ck)
             for m, r, hosts, q, pi, po, p, ck in JOINS]
    applied = ms.apply_joins(ms.seed_state(FIRST_EPOCH), joins)
    assert ms.canonical_json(applied) == menus["joined"], "with_joins is not apply_joins"
    carried = ms.carry(ms.from_json(menus["seed"]))
    carried_row = {"from": "seed", "epoch": carried.epoch, "sha256": ms.menu_hash(carried)}

    cases = []
    for case in CASES:
        raw, rows, W, b, H, lam = case_inputs(menus, case)
        head_bytes = head_npz(rows, W, b, means=(case[1] == "few"))
        head = head_eval.load_head_v4(head_bytes)
        assert head.models == rows
        state = ms.from_json(raw)
        # What a validator computes for the seat holder (and publishes): challenge_picks.
        if lam is None:
            picks = picks_v4.challenge_picks(head, state, H)
        else:      # challenge_picks takes the benchmark lambda; the same call with another
            picks = head_odds.picks_and_odds_v4(
                head, state, H, lam=lam,
                exclude=frozenset(e.id for e in state.entries if not ms.is_full(e))).picks
        not_full = frozenset(e.id for e in state.entries if not ms.is_full(e))
        res = head_odds.picks_and_odds_v4(head, state, H, lam=lam, exclude=not_full)
        assert tuple(res.picks) == tuple(picks)
        unexcluded = head_odds.picks_and_odds_v4(head, state, H, lam=lam).picks
        head_hash = hashlib.sha256(head_bytes).hexdigest()
        cases.append({"case": list(case), "W_sha256": sha(W), "b_sha256": sha(b),
                      "H_sha256": sha(H), "head_sha256": head_hash, "entries": list(res.entries),
                      "picks": list(picks), "odds_sha256": sha(res.odds),
                      "odds_first_row": res.odds[0].tolist(),
                      "picks_if_provisional_were_pickable_differ": sum(
                          a != b for a, b in zip(picks, unexcluded, strict=True)),
                      "holder_picks": picks_v4.holder_picks_doc(head_hash, picks, state.ids())})

    verdicts = []
    for name, z in acceptance_cases():
        try:
            head_eval.validate_head_v4(z)
            verdicts.append({"name": name, "ok": True, "error": None})
        except ValueError as e:
            verdicts.append({"name": name, "ok": False, "error": str(e)})

    def file_sha(rel):
        with open(os.path.join(root, rel), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "menu_seed.json"), "wb") as f:
        f.write(seed_raw)
    source = {
        "what": "Fixtures generated by scripts/make_v4_fixtures.py from fugal-subnet's own v4 "
                "code. fugal/menu_v4.py re-implements the v4 menu reader's serving view and "
                "picks_v4.challenge_picks (the seat holder's published picks); "
                "tests/test_v4_menu.py proves equality on these.",
        "repository": "https://github.com/fugal-ai/fugal-subnet",
        "branch": branch, "commit": commit, "numpy": np.__version__,
        "first_epoch": FIRST_EPOCH,
        "files": {rel: file_sha(rel) for rel in PINNED},
        "seed": {"from": "fugal_subnet/routing_data/menu_v4_seed.json via "
                         "menu_state.canonical_json(seed_state(first_epoch))",
                 "sha256": hashlib.sha256(seed_raw).hexdigest()},
    }
    with open(os.path.join(out_dir, "SOURCE.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(source, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out_dir, "cases.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"menus": menu_rows, "carried": carried_row, "cases": cases,
                   "acceptance": verdicts, "lambda_note": "null = the benchmark lambda 1"},
                  f, indent=1, sort_keys=True)
        f.write("\n")
    total = sum(c["case"][5] for c in cases)
    print(f"wrote {out_dir}: {len(menu_rows)} menus, {len(cases)} cases, {total} embeddings, "
          f"{len(verdicts)} acceptance verdicts (subnet {commit[:12]})")


# ---- reveals from the subnet's offline rehearsal ------------------------------------------
# The fields of a v4 reveal the product reads (fugal/subnet.py, scripts/follow_champion.py);
# everything else is dropped to keep the fixture small. Nested values are copied verbatim.
REVEAL_FIELDS = ("epoch_id", "protocol_version", "routing_protocol", "models", "head_hashes",
                 "routing_decisions", "champion", "menu")
# (name, the run's root validator directory under --rehearsal, first and last epoch kept):
# the flip run (v3 to v4 at epoch 12, a proposal joining as a provisional entry at 14 and made
# full at 16, an entry retired at 17, the seat empty throughout) and the seat-take run (the
# seat empty, filled at 22, held, taken at 25, held).
REHEARSAL_SETS = (("flip", "root", 11, 17), ("seat-take", "seat-take/root", 20, 27))


def trim_reveal(r):
    out = {k: r[k] for k in REVEAL_FIELDS if k in r}
    out["questions"] = [{"question_id": q["question_id"], "prompt": q["prompt"]} for q in r["questions"]]
    p = r.get("picks_v4") or {}
    if p:
        out["picks_v4"] = {k: p[k] for k in ("holder", "holder_picks", "list") if k in p}
    st = r.get("v2_state") or {}
    seat = st.get("seat") or {}
    out["v2_state"] = {"owners": st.get("owners", {}),
                       "seat": {k: seat[k] for k in ("protocol", "champion", "champion_since",
                                                     "history", "epoch", "holders") if k in seat}}
    return out


def from_rehearsal(src_dir, out_dir, commit):
    import numpy as np
    dest = os.path.join(out_dir, "rehearsal")
    os.makedirs(os.path.join(dest, "menus"), exist_ok=True)
    os.makedirs(os.path.join(dest, "heads"), exist_ok=True)
    qids = None
    for name, root, first, last in REHEARSAL_SETS:
        run = os.path.dirname(os.path.join(src_dir, root))
        with np.load(os.path.join(run, "embeddings.npz"), allow_pickle=False) as z:
            ids, H = [str(q) for q in z["question_ids"]], z["H"]
        regenerated = (np.random.RandomState(0).uniform(-1, 1, size=(len(ids), 1024)) * 0.05
                       ).astype(np.float32)
        if not np.array_equal(regenerated, H) or (qids is not None and ids != qids):
            raise SystemExit("the rehearsal's embeddings are not RandomState(0) draws over its pool")
        qids, emb_sha = ids, hashlib.sha256(H.tobytes()).hexdigest()
        menus_dir = os.path.join(src_dir, root, "state.json.menu", "menus")
        heads_dir = os.path.join(src_dir, root, "state.json.v4replay", "heads")
        os.makedirs(os.path.join(dest, name), exist_ok=True)
        n = 0
        for k in range(first, last + 1):
            path = os.path.join(src_dir, root, "epochs", f"e{k:08d}", "reveal.json")
            if not os.path.exists(path):
                continue
            with open(path, "rb") as f:
                t = trim_reveal(json.loads(f.read()))
            if isinstance(t.get("menu"), dict):
                h = t["menu"]["source"]["hash"]
                with open(os.path.join(menus_dir, h + ".json"), "rb") as f:
                    raw = f.read()
                assert hashlib.sha256(raw).hexdigest() == h
                with open(os.path.join(dest, "menus", h + ".json"), "wb") as f:
                    f.write(raw)
            hp = (t.get("picks_v4") or {}).get("holder_picks") or {}
            if hp:
                with open(os.path.join(heads_dir, hp["head"]), "rb") as f:
                    raw = f.read()
                assert hashlib.sha256(raw).hexdigest() == hp["head"]
                with open(os.path.join(dest, "heads", hp["head"] + ".npz"), "wb") as f:
                    f.write(raw)
            with open(os.path.join(dest, name, f"{t['epoch_id']}.reveal.json"), "w",
                      encoding="utf-8", newline="\n") as f:
                json.dump(t, f, sort_keys=True, separators=(",", ":"))
                f.write("\n")
            n += 1
        print(f"wrote {os.path.join(dest, name)}: {n} reveals")
    with open(os.path.join(dest, "SOURCE.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"what": "Root reveals of fugal-subnet scripts/rehearsal_v4.py (offline, "
                           "in-process: the shipped validator and miner loops with a fake chain, "
                           "store and provider), trimmed to the fields fugal-core reads; the menus "
                           "they were carried from; the seat holders' heads; the runs' pool "
                           "question ids. The runs' embeddings are (RandomState(0).uniform(-1, 1, "
                           "(len(question_ids), 1024)) * 0.05).astype(float32), row i for "
                           "question_ids[i].",
                   "commit": commit, "sets": [list(x) for x in REHEARSAL_SETS],
                   "fields": list(REVEAL_FIELDS)
                   + ["questions[question_id, prompt]", "picks_v4{holder, holder_picks, list}",
                      "v2_state{owners, seat{protocol, champion, champion_since, history, "
                      "epoch, holders}}"],
                   "embeddings_sha256": emb_sha, "question_ids": qids}, f, indent=0, sort_keys=True)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(prog="python scripts/make_v4_fixtures.py", description=__doc__.split("\n")[1])
    ap.add_argument("--subnet", default=os.environ.get("FUGAL_SUBNET_DIR",
                                                       os.path.expanduser("~/fugal-subnet")))
    ap.add_argument("--commit", default="v4/int", help="a commit or branch of the subnet")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--rehearsal", help="a directory rehearsal_v4.py --keep left, from --commit")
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
        cmd = ["uv", "run", "--offline", "--no-project", "--python", "3.12", "--with", "numpy==2.2.6",
               "python", "-I", os.path.abspath(__file__), "--child", "--root", tmp,
               "--out", os.path.abspath(args.out), "--commit", commit, "--branch", args.commit]
        subprocess.run(cmd, check=True, cwd=tmp)
    if args.rehearsal:
        from_rehearsal(args.rehearsal, os.path.abspath(args.out), commit)


if __name__ == "__main__":
    sys.exit(main())
