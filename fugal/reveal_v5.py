# Fugal — Apache-2.0. See NOTICE.
"""Reading a protocol v5 reveal: the seat holder, the holder's published picks, and what the
seat's evidence says about two heads. Pure stdlib; raises subnet.ParityError for a field that
is present but malformed, and returns None where a reveal publishes nothing.

Protocol v5 (fugal-subnet fugal_subnet/v5_epoch.py, exam_v5.py, seat_v5.py) scores a head's
real picks on RouterArena's cost/accuracy trade-off, each head picking at its OWN lam. The
reveal of epoch E publishes (v5_epoch.SPEC_KEY and friends):

    "seat_v5":       {"state": {"holder", "holder_since", "history",
                                "fallback", "reverted"},   # the last two: v5.1 only
                      "evidence": {"holder_before", "holder", "event", ...,
                                   "heads": {<sha256>: {"vs_holder": {n, lower, passes},
                                                        "vs_holder_head": <sha256>,
                                                        "holder_over_upgrade": {...}, ...}}}}
    "exam_spec_v5":  {"epoch": E + SPEC_LAG, "spec": <canonical JSON>, "spec_hash": sha256(spec)}
    "exam_costs_v5": {"epoch": E + SPEC_LAG, "costs": {<entry id>: <pick cost, nanodollars>}}

and no `champion` block. From the v5.1 block (fugal-subnet v0.11.0) the state may also carry
`fallback` (the previous holder, kept while the holder's update is unproven) and `reverted`
(heads the seat reverted from), and a `heads_v5` row may carry a fifth field (a tie key):
this module reads extra keys and fields tolerantly and needs neither. The spec
(exam_v5.ExamSpec.to_json) holds the exam's question ids
and each contender's pick per question ("" for none), made at the head's own lam, priced per
entry, on the menu of epoch `spec_menu_epoch(E + 2)`: E + 1 from protocol v5.1.1 (the NEXT
reveal's `menu` field), E before it (the publishing reveal's own). Prompts are not
published: question ids name questions of the public v5 pool, and what routers embed is the
pool's `route_text` (the question without RouterArena's instruction template), which the
caller supplies (`load_route_texts`). From v5.1 some questions are asked with their options
remixed (`remix`), and the picks are made on the root's published exam embeddings (`emb`,
`decode_exam_embeddings`).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re

from fugal.subnet import ParityError

_HEX64 = re.compile(r"[0-9a-f]{64}")

SEAT_KEY = "seat_v5"              # v5_epoch.SEAT_KEY
SPEC_KEY = "exam_spec_v5"         # v5_epoch.SPEC_KEY
COSTS_KEY = "exam_costs_v5"       # v5_epoch.COSTS_KEY: the spec's pick costs per entry
NANO = 1_000_000_000              # v5_epoch.NANO: a published cost is int(pick cost x NANO)
UNITS_PER_POINT = 1_000_000       # config.BOUND_UNITS_PER_POINT_V4: bound units per S-point
MAX_SPEC_BYTES = 16 * 1024 * 1024
MAX_EXAM_QUESTIONS = 2000         # an exam holds at most EXAM_QUESTIONS_V5 (500); a bound
MAX_POOL_BYTES = 1 << 30

# From protocol v5.1 an exam asks some questions with their options remixed (the spec's
# `remix`: question id -> the option order it was asked in), and the picks are made on
# embeddings the root computes for the exam and publishes once, by exam epoch, in its public
# bucket (fugal-subnet epoch_embeddings.py): `<netuid>/emb/<exam epoch id>.bin`, a canonical
# JSON header line then float32 rows, whose sha256 the spec names (`emb`). Those bytes are
# what every validator picks on, so they are what parity reads.
EMB_FORMAT = "fugal-epoch-embeddings-v1"       # epoch_embeddings.FORMAT
EMB_DIM = 1024
MAX_EMB_BYTES = 500 * EMB_DIM * 4 + 2_000_000  # epoch_embeddings.MAX_ARTIFACT_BYTES
# The subnet's own agreement rule for two hosts' rows of the same text
# (epoch_embeddings.TOLERANCE_MAX_ABS / TOLERANCE_MIN_COSINE).
EMB_MAX_ABS = 1e-4
EMB_MIN_COSINE = 0.99999
# Which menu an exam's picks are made on (fugal-subnet v5_epoch.spec_menu_epoch): before
# protocol v5.1.1, the menu of the deciding epoch (spec epoch - 2, the publishing reveal's
# own); from v5.1.1 (keyed on the SPEC's epoch), the menu of spec epoch - 1, which is the
# NEXT reveal's `menu` field. The switch is a block per chain, as in the subnet's config:
# finney compiles FINNEY_V5_1_1_BLOCK = 9,642,240 (epoch 26,784 at 360 blocks an epoch);
# any other chain reads FUGAL_V5_1_1_BLOCK and is off while it is unset.
BLOCKS_PER_EPOCH = 360                         # v5_rules.BLOCKS_PER_EPOCH
FINNEY_NETUID = 70                             # SN70: the mainnet subnet
FINNEY_V5_1_1_BLOCK = 9_642_240                # config.FINNEY_V5_1_1_BLOCK
V5_1_1_FIRST_EPOCH = FINNEY_V5_1_1_BLOCK // BLOCKS_PER_EPOCH
SPEC_LAG = 2                                   # v5_epoch.SPEC_LAG


def protocol_of(reveal) -> int | None:
    try:
        return int(reveal.get("protocol_version") or 1)
    except (TypeError, ValueError, AttributeError):
        return None


def _hash(h):
    return h if isinstance(h, str) and _HEX64.fullmatch(h) else None


def holder_of(reveal) -> str | None:
    """The seat holder after this epoch: `seat_v5.state.holder` (the evidence's `holder` when
    no state is published); None when there is none."""
    seat = reveal.get(SEAT_KEY) if isinstance(reveal, dict) else None
    if not isinstance(seat, dict):
        return None
    state, ev = seat.get("state"), seat.get("evidence")
    if isinstance(state, dict) and "holder" in state:
        return _hash(state.get("holder"))
    return _hash(ev.get("holder")) if isinstance(ev, dict) else None


def _state(reveal) -> dict | None:
    seat = reveal.get(SEAT_KEY) if isinstance(reveal, dict) else None
    state = seat.get("state") if isinstance(seat, dict) else None
    return state if isinstance(state, dict) else None


def fallback_of(reveal) -> str | None:
    """v5.1: the seat's fallback after this epoch (`seat_v5.state.fallback`: the previous
    holder, kept while the holder's update is unproven), or None (none, or before v5.1)."""
    state = _state(reveal)
    return _hash(state.get("fallback")) if state is not None else None


def reverted_of(reveal) -> tuple[str, ...]:
    """v5.1: the heads the seat has reverted from (`seat_v5.state.reverted`), well-formed
    hashes only; () before v5.1 or when none."""
    state = _state(reveal)
    got = state.get("reverted") if state is not None else None
    if not isinstance(got, (list, tuple)):
        return ()
    return tuple(h for h in (_hash(x) for x in got) if h is not None)


def heads_of(reveal) -> dict:
    """{head sha256: (coldkey, hotkey, first commit block, last seen epoch)} from the reveal's
    `heads_v5` book. A row may have 4 fields (v5), 5 (v5.1 adds a tie key, ignored here) or
    6 (v0.12.0: a format-2 head, the tie key then 2; the format is read from the head's bytes,
    fugal/head_v2.py); malformed rows are skipped. {} when the reveal publishes no book."""
    book = reveal.get("heads_v5") if isinstance(reveal, dict) else None
    out = {}
    if not isinstance(book, dict):
        return out
    for h, row in book.items():
        if _hash(h) is None or not isinstance(row, (list, tuple)) or len(row) not in (4, 5, 6):
            continue
        if len(row) == 6 and (type(row[5]) is not int or row[5] != 2):
            continue                         # a sixth field is the head's format, 2
        ck, hk, block, seen = row[:4]
        if (isinstance(ck, str) and isinstance(hk, str)
                and all(isinstance(x, int) and not isinstance(x, bool) for x in (block, seen))):
            out[h] = (ck, hk, block, seen)
    return out


def spec_of(reveal) -> dict | None:
    """The exam spec a reveal publishes, decoded and checked against its hash and epoch
    (v5_epoch.spec_from_reveal), or None when it publishes none."""
    eid = reveal.get("epoch_id") if isinstance(reveal, dict) else None
    f = reveal.get(SPEC_KEY) if isinstance(reveal, dict) else None
    if not f:
        return None
    if not isinstance(f, dict) or sorted(f) != ["epoch", "spec", "spec_hash"]:
        raise ParityError(f"reveal {eid}: {SPEC_KEY} is not {{epoch, spec, spec_hash}}")
    text = f["spec"]
    if not isinstance(text, str) or len(text) > MAX_SPEC_BYTES:
        raise ParityError(f"reveal {eid}: the exam spec is not a bounded string")
    raw = text.encode("ascii", errors="strict") if text.isascii() else None
    if raw is None or hashlib.sha256(raw).hexdigest() != f["spec_hash"]:
        raise ParityError(f"reveal {eid}: the exam spec does not hash to its spec_hash")
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise ParityError(f"reveal {eid}: the exam spec is not JSON: {e}") from None
    if not isinstance(doc, dict) or doc.get("epoch") != f["epoch"] or type(f["epoch"]) is not int:
        raise ParityError(f"reveal {eid}: the exam spec is not for the epoch it names")
    qs = doc.get("questions")
    if (not isinstance(qs, list) or len(qs) > MAX_EXAM_QUESTIONS
            or not all(isinstance(q, str) for q in qs) or len(set(qs)) != len(qs)):
        raise ParityError(f"reveal {eid}: the exam's questions are not distinct ids")
    picks = doc.get("picks")
    if not isinstance(picks, dict):
        raise ParityError(f"reveal {eid}: the exam's picks are not an object")
    for h, p in picks.items():
        if (_hash(h) is None or not isinstance(p, list) or len(p) != len(qs)
                or not all(isinstance(x, str) for x in p)):
            raise ParityError(f"reveal {eid}: the exam's picks for {str(h)[:16]} are not one "
                              f"entry id per question")
    return doc


def costs_of(reveal) -> dict | None:
    """{entry id: pick cost in nanodollars} the reveal publishes for its exam spec
    (v5_epoch.spec_reveal: int(menu_state.pick_costs x NANO) on the menu the picks were made
    on), or None when it publishes none; ParityError when malformed or for another epoch."""
    eid = reveal.get("epoch_id") if isinstance(reveal, dict) else None
    c = reveal.get(COSTS_KEY) if isinstance(reveal, dict) else None
    if not c:
        return None
    spec = reveal.get(SPEC_KEY)
    costs = c.get("costs") if isinstance(c, dict) else None
    if (not isinstance(costs, dict) or type(c.get("epoch")) is not int
            or not isinstance(spec, dict) or c["epoch"] != spec.get("epoch")
            or not all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in costs.items())):
        raise ParityError(f"reveal {eid}: {COSTS_KEY} is not {{epoch, costs}} for its exam spec")
    return dict(costs)


def menu_costs_nd(menu) -> dict:
    """The menu's pick costs as the subnet publishes them: int(pick cost x NANO) per entry."""
    return {e: int(c * NANO) for e, c in menu.pick_costs().items()}


def holder_picks(reveal, texts=None):
    """(head, [(question id, entry id or None), ...], {qid: route text}, menu view) for the
    seat holder's picks in the exam spec this reveal publishes, or None when the reveal names
    no holder, publishes no spec, or the spec has no picks for the holder. `texts` maps
    question ids to the pool's route_text (only the exam's questions are returned); the menu
    view is the reveal itself (the spec's picks were made on its epoch's menu before v5.1.1;
    from v5.1.1 on the next epoch's: spec_menu_epoch)."""
    head = holder_of(reveal)
    spec = spec_of(reveal)
    if head is None or spec is None or head not in spec["picks"]:
        return None
    qs, ps = spec["questions"], spec["picks"][head]
    texts = texts or {}
    prompts = {q: texts[q] for q in qs if isinstance(texts.get(q), str)}
    return head, [(q, p or None) for q, p in zip(qs, ps, strict=True)], prompts, reveal


def verdict(reveal, new, old):
    """What this reveal's seat evidence shows of head `new` against head `old`:
    ("better", lower bound in S-points) when `new` beat `old` by the take margin;
    ("worse", -lower bound) when `old` was shown better than `new` (an upgrade refused);
    None when the evidence compares them in neither way."""
    seat = reveal.get(SEAT_KEY) if isinstance(reveal, dict) else None
    ev = seat.get("evidence") if isinstance(seat, dict) else None
    heads = ev.get("heads") if isinstance(ev, dict) else None
    d = heads.get(new) if isinstance(heads, dict) else None
    if not isinstance(d, dict):
        return None
    vs = d.get("vs_holder")
    if d.get("vs_holder_head") == old and isinstance(vs, dict) and vs.get("passes") is True:
        return "better", _points(vs.get("lower"))
    worse = d.get("holder_over_upgrade")
    if (ev.get("holder_before") == old and isinstance(worse, dict)
            and worse.get("passes") is True):
        return "worse", -_points(worse.get("lower"))
    return None


def _points(lower):
    return lower / UNITS_PER_POINT if isinstance(lower, int) and not isinstance(lower, bool) else None


def load_route_texts(path) -> dict:
    """{question id: route_text} from a v5 pool file as fugal-subnet scripts/build_pool_v5.py
    writes it (a JSON list of items, gzip when the name ends .gz), or ParityError."""
    try:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rb") as f:
            raw = f.read(MAX_POOL_BYTES + 1)
    except OSError as e:
        raise ParityError(f"v5 pool {path} unreadable: {e}") from e
    if len(raw) > MAX_POOL_BYTES:
        raise ParityError(f"v5 pool {path} is larger than {MAX_POOL_BYTES} bytes")
    try:
        items = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise ParityError(f"v5 pool {path} is not JSON: {e}") from None
    if not isinstance(items, list):
        raise ParityError(f"v5 pool {path} is not a list of questions")
    out = {}
    for q in items:
        if isinstance(q, dict) and isinstance(q.get("question_id"), str) \
                and isinstance(q.get("route_text"), str):
            out[q["question_id"]] = q["route_text"]
    if not out:
        raise ParityError(f"v5 pool {path} names no question with a route_text")
    return out


def v5_1_1_first_epoch(netuid: int = FINNEY_NETUID, env=None) -> int | None:
    """The first epoch of protocol v5.1.1 on this subnet's chain (v5_rules.first_epoch):
    FUGAL_V5_1_1_BLOCK when set (any chain, as the subnet reads it off finney), else
    finney's compiled block for netuid 70, else None (off: a testnet or a local rehearsal
    without the variable). A block that is not an epoch boundary is refused."""
    import os
    raw = ((os.environ if env is None else env).get("FUGAL_V5_1_1_BLOCK") or "").strip()
    if raw:
        if not raw.isdigit() or int(raw) % BLOCKS_PER_EPOCH:
            from fugal.subnet import LocalInputError
            raise LocalInputError(f"FUGAL_V5_1_1_BLOCK={raw!r} is not an epoch boundary block")
        return int(raw) // BLOCKS_PER_EPOCH
    return V5_1_1_FIRST_EPOCH if int(netuid) == FINNEY_NETUID else None


def spec_menu_epoch(spec_epoch: int, v511_first_epoch: int | None = V5_1_1_FIRST_EPOCH) -> int:
    """The epoch whose menu the exam of `spec_epoch` was picked on (v5_epoch.spec_menu_epoch);
    `v511_first_epoch` None means v5.1.1 is off on that chain."""
    e = int(spec_epoch)
    return e - 1 if v511_first_epoch is not None and e >= v511_first_epoch else e - SPEC_LAG


def remixed(spec) -> set:
    """The question ids an exam asked with a remixed option order (spec `remix`, v5.1): their
    text is not the pool's route_text, so no host can embed them from the pool."""
    out = set()
    for item in spec.get("remix") or []:
        if not (isinstance(item, list) and len(item) == 2 and isinstance(item[0], str)):
            raise ParityError("the exam spec's remix is not [question id, option order] pairs")
        out.add(item[0])
    return out


def emb_hash(spec) -> str | None:
    """The sha256 of the exam embeddings the spec's picks were made on (`emb`), or None (a
    v5 spec before v5.1, picked on the pinned pool embeddings)."""
    h = spec.get("emb")
    if h in (None, ""):
        return None
    if _hash(h) is None:
        raise ParityError("the exam spec's emb is not a sha256")
    return h


def emb_key(netuid: int, exam_epoch: int) -> str:
    """epoch_embeddings.artifact_key: `<netuid>/emb/<exam epoch id>.bin`."""
    return f"{int(netuid)}/emb/e{int(exam_epoch):08d}.bin"


def decode_exam_embeddings(data: bytes, expected_sha256: str):
    """(question ids, float32 rows) from the root's exam embeddings artifact, or ParityError:
    the bytes must hash to the spec's `emb` and be the canonical encoding
    (epoch_embeddings.encode / decode)."""
    if not isinstance(data, (bytes, bytearray)) or len(data) > MAX_EMB_BYTES:
        raise ParityError("not an exam embeddings artifact (size)")
    got = hashlib.sha256(bytes(data)).hexdigest()
    if got != expected_sha256:
        raise ParityError(f"the exam embeddings hash to {got[:16]}, not the spec's {str(expected_sha256)[:16]}")
    head, sep, body = bytes(data).partition(b"\n")
    try:
        doc = json.loads(head.decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        raise ParityError("the exam embeddings header is not ASCII JSON") from None
    qids = doc.get("qids") if isinstance(doc, dict) else None
    if (not sep or not isinstance(doc, dict) or doc.get("format") != EMB_FORMAT
            or doc.get("dim") != EMB_DIM or doc.get("dtype") != "<f4" or not isinstance(qids, list)
            or not all(isinstance(q, str) for q in qids) or len(set(qids)) != len(qids)):
        raise ParityError("the exam embeddings header is not an epoch embeddings header")
    if len(body) != len(qids) * EMB_DIM * 4:
        raise ParityError(f"the exam embeddings hold {len(body)} bytes of rows for {len(qids)} questions")
    import numpy as np
    rows = np.frombuffer(body, dtype="<f4").reshape(len(qids), EMB_DIM)
    if not np.isfinite(rows).all():
        raise ParityError("the exam embeddings hold a value that is not finite")
    return list(qids), rows


def rows_agree(local, published) -> str | None:
    """Why `local` rows are not `published` ones within the subnet's agreement rule
    (epoch_embeddings.close: every element within EMB_MAX_ABS, every row's cosine at least
    EMB_MIN_COSINE), or None when they agree."""
    import numpy as np
    a = np.asarray(local, dtype=np.float64)
    b = np.asarray(published, dtype=np.float64)
    if a.shape != b.shape:
        return f"shape {a.shape} is not {b.shape}"
    if a.size == 0:
        return None
    d = float(np.max(np.abs(a - b)))
    if d > EMB_MAX_ABS:
        return f"max |difference| {d:.3g} > {EMB_MAX_ABS}"
    cos = np.sum(a * b, axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
    if float(np.min(cos)) < EMB_MIN_COSINE:
        return f"min cosine {float(np.min(cos)):.9f} < {EMB_MIN_COSINE}"
    return None
