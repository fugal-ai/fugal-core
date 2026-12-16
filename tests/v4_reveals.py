"""Protocol v4 reveals in the final format, for the landing and following tests.

A v4 reveal (fugal-subnet v4/int; scripts/make_v4_fixtures.py records the commit) names
the menu its epoch ran on and the published menu it was carried from,

    "menu": {"epoch": "e…", "hash": <sha256>, "source": {"epoch": "e…", "hash": <sha256>}}

and publishes the seat holder's picks on the epoch's challenge list (the holder answers no
scored question, so it has no routing decisions):

    "picks_v4": {"list": [[question_id, category], …],
                 "holder_picks": {"head": <sha256>, "picks": base64 int8 per list question,
                                  index into "models", -1 for none}, …}

Only the scored slice's prompts are published (`questions`). `rehearsal()` reads the reveals
the subnet's own offline rehearsal wrote (tests/fixtures/v4/rehearsal/).
"""
import base64
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from fugal import menu_v4, subnet

FIX = Path(__file__).resolve().parent / "fixtures" / "v4"
REHEARSAL = FIX / "rehearsal"
UID = 12


def holder_doc(head_hash, picks, models):
    """picks_v4.holder_picks_doc, for picks the product computed (scenario tests)."""
    index = {m: i for i, m in enumerate(models)}
    raw = np.asarray([-1 if p is None else index[p] for p in picks], dtype="<i1").tobytes()
    return {"head": head_hash, "picks": base64.b64encode(raw).decode("ascii")}


def source_for(menu, back):
    """(source bytes, source epoch index): the menu `back` epochs earlier, whose carry is
    `menu` (menu_state.carry changes only the epoch)."""
    k = menu.epoch - back
    return menu_v4.carried(menu.raw, k), k


def build(menu, head_hash, doc, n, eid=None, back=2, slice_n=None, champion="holder",
          event="hold", uid=UID, seed=1):
    """A final-format v4 reveal on `menu` whose holder picks are `doc` over list questions
    q0000…q{n-1} (in that order); the first `slice_n` (default 3/4) have prompts. Returns
    (reveal, source bytes): the store holds the source, not the carried menu itself."""
    if eid and eid != menu.epoch_id:            # the same menu, carried to the reveal's epoch
        menu = menu_v4.parse(menu_v4.carried(menu.raw, menu_v4.epoch_index(eid)))
    qids = [f"q{i:04d}" for i in range(n)]
    slice_n = (n * 3) // 4 if slice_n is None else slice_n
    published = qids[:slice_n]
    random.Random(seed).shuffle(published)
    src_raw, src_k = source_for(menu, back) if back else (menu.raw, menu.epoch)
    holder = head_hash if champion == "holder" else champion
    reveal = {
        "epoch_id": menu.epoch_id, "protocol_version": 4,
        "routing_protocol": subnet.routing_identity(1), "models": list(menu.ids()),
        "menu": {"epoch": menu.epoch_id, "hash": menu.hash,
                 "source": {"epoch": menu_v4.epoch_id(src_k),
                            "hash": hashlib.sha256(src_raw).hexdigest()}},
        "questions": [{"question_id": q, "prompt": f"question {q}?"} for q in published],
        "head_hashes": {str(uid): head_hash} if uid is not None else {},
        "routing_decisions": {str(uid): []} if uid is not None else {},
        "picks_v4": {"holder": holder, "list": [[q, "knowledge"] for q in qids],
                     "holder_picks": doc, "items": {}, "routing_vs_r": {}},
        "v2_state": {"owners": {head_hash: "5SyntheticHotkey"},
                     "seat": {"protocol": 4, "champion": holder, "champion_since": 1,
                              "history": [], "epoch": menu.epoch, "holders": {}}},
        "champion": {"event": event, "champion": holder, "bar": holder, "detail": []},
        "memo_v4": {"a field": "this product does not read"},
    }
    return reveal, src_raw


def embedder(H):
    """embed(prompts) for prompts `question q{i}?`: row i of H."""
    def embed(prompts):
        return np.stack([H[int(p.rsplit("q", 1)[1].rstrip("?"))] for p in prompts])
    return embed


# ---- the subnet's rehearsal ----------------------------------------------------------------
def rehearsal_source():
    return json.loads((REHEARSAL / "SOURCE.json").read_text())


def rehearsal_hidden():
    """{question id: embedding} of the rehearsal runs (RandomState(0) draws over the pool)."""
    src = rehearsal_source()
    qids = src["question_ids"]
    H = (np.random.RandomState(0).uniform(-1, 1, size=(len(qids), 1024)) * 0.05).astype(np.float32)
    assert hashlib.sha256(H.tobytes()).hexdigest() == src["embeddings_sha256"]
    return {q: H[i] for i, q in enumerate(qids)}


def rehearsal_menus(tmp):
    """A MenuStore over a copy of the rehearsal's published menus in `tmp` (rebuilt carried
    menus are cached there, never in the fixtures)."""
    import shutil
    dest = Path(tmp) / "rehearsal-menus"
    if not dest.exists():
        shutil.copytree(REHEARSAL / "menus", dest)
    return menu_v4.MenuStore(str(dest))


def rehearsal(name):
    """[(epoch id, reveal)] of one rehearsal run's kept reveals, oldest first."""
    return [(p.name.split(".")[0], json.loads(p.read_text()))
            for p in sorted((REHEARSAL / name).glob("e*.reveal.json"))]


def rehearsal_embedder():
    """embed(prompts) for the rehearsal's prompts (each names its question id)."""
    hidden = rehearsal_hidden()
    by_prompt = {}
    for name in ("flip", "seat-take"):
        for _, r in rehearsal(name):
            for q in r["questions"]:
                by_prompt[q["prompt"]] = hidden[q["question_id"]]

    def embed(prompts):
        return np.stack([by_prompt[p] for p in prompts])
    return embed
