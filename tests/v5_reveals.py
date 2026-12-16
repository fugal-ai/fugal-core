"""Protocol v5 reveals built from what fugal-subnet's own v5 code publishes.

tests/fixtures/v5 (scripts/make_v5_fixtures.py records the subnet commit) holds, for a
synthetic epoch on the subnet's seed menu: two heads (holder lam 20, challenger lam 5),
their picks by exam_v5.exam_picks, the exam spec as v5_epoch.spec_reveal publishes it, and
the seat as seat_v5.decide decided it two ways ("hold", "take"), as v5_epoch.score_epoch
publishes it. A reveal here is a v4-shaped reveal of the same epoch (its `menu` field names
the menu the picks were made on) with the v4-only fields removed, `protocol_version` 5, and
those subnet-made fields added. v5 publishes no prompts: question ids name pool questions,
and their route texts come from the pool (`texts`).
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

import v4_reveals as R4
from fugal import menu_v4

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures" / "v5"
CASES = json.loads((FIX / "cases.json").read_text())


def generator():
    spec = importlib.util.spec_from_file_location("make_v5_fixtures", REPO / "scripts/make_v5_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = generator()
B = G.v4_builders()
MENU_RAW = (FIX / "menu_seed.json").read_bytes()
MENUS = dict(B.menu_variants(json.loads(MENU_RAW)))
MENU = menu_v4.parse(MENUS["seed"])
H = B.hidden(CASES["n"], CASES["hidden_seed"])
QIDS = CASES["question_ids"]
HEADS = G.heads(MENUS)                       # name -> (rows, W, b, head bytes)
HASH = {k: hashlib.sha256(v[3]).hexdigest() for k, v in HEADS.items()}
TEXTS = {q: f"route text {q}" for q in QIDS}


def embed(texts):
    """embed(route texts) -> rows of H (`route text v5q0012` is row 12)."""
    return np.stack([H[int(t.rsplit("v5q", 1)[1])] for t in texts])


def build(scenario="hold", eid=None, back=2):
    """(reveal, source bytes): the epoch's reveal with the subnet's spec and the scenario's
    seat block. `eid` carries the menu to a later epoch (the spec's picks were made on the
    fixtures' menu; a carried menu prices and routes identically)."""
    menu = MENU if not eid else menu_v4.parse(menu_v4.carried(MENU.raw, menu_v4.epoch_index(eid)))
    v4, src = R4.build(menu, HASH["holder"], {}, 8, back=back)
    r = copy.deepcopy(v4)
    for k in ("picks_v4", "memo_v4", "champion", "questions"):
        r.pop(k, None)
    r["protocol_version"] = 5
    r["v2_state"]["seat"]["protocol"] = 5
    r["head_hashes"] = {"12": HASH["holder"], "13": HASH["challenger"]}
    r["routing_decisions"] = {}
    r.update(copy.deepcopy(CASES["spec_fields"]))
    r.update(copy.deepcopy(CASES["scenarios"][scenario]))
    return r, src


def pool_file(path):
    """A v5 pool file (the shape fugal-subnet scripts/build_pool_v5.py writes) for the exam."""
    Path(path).write_text(json.dumps([{"question_id": q, "route_text": t, "prompt": "templated " + t}
                                      for q, t in TEXTS.items()]))
    return str(path)
