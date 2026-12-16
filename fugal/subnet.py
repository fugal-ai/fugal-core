# Fugal — Apache-2.0. See NOTICE.
"""subnet.py — what a fugal-subnet head means, and proof that core serves it identically.

A head trained on the subnet (SN70) is a `fugal-success-v1` artifact (success_contract.py).
That contract fixes the embedding (profile_id) and the decision rule. What it does NOT fix is
which model menu, token manifest and price table the head was scored under: that is the
subnet's *protocol* version, and it is declared inside the head, never guessed:

    cost_profile_id == digest(token manifest)   ->  protocol 1, 2 or 3 (data/subnet/;
                                                   v3: menu A or menu B)

An unknown cost profile is refused. Under its protocol the subnet picks, for every question,

    p        = sigmoid(W @ h + b)                       # success_contract.predictions
    cost[i]  = mean_in_tokens[i]*in[i] + mean_out_tokens[i]*out[i]   (pinned prices)
    pick     = rank(p, cost, lam=1.0)[0]                # utilities on a 1e-4 grid, first max

(fugal_subnet/tee/harness.py::_route_question and routing_protocol.benchmark_costs_for).
Core reproduces that exactly when it serves the head with the protocol's pinned price table
and the head's lam of 1.0; `prices_path_for` makes that the default.

The second half of this module reads a published reveal and checks core's picks against the
`routing_decisions` the validators recorded for the head's uid. That is the parity proof:
same bytes in, same model out, question by question.

Pure numpy at import. Only `embed()` needs torch/transformers and the pinned backbone.

Derived from fugal-subnet (MIT): the pinned tables in data/subnet/ are verbatim copies, and
the reveal ordering rules restate neurons/validator.py::_extract_routing_decisions. See NOTICE.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from fugal import head_v2
from fugal import success_contract as success

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBNET_DATA = os.path.join(REPO, "data", "subnet")

# The live benchmark's lambda: a consensus constant in fugal-subnet, never a miner setting.
BENCHMARK_LAMBDA = 1.0

# protocol -> (protocol name hashed into reveals, price table, token manifest)
PROTOCOLS = {
    1: ("fugal-testnet-success-v1", "models_v1.json", "benchmark_tokens_v1.json"),
    2: ("fugal-success-v2", "models_v2.json", "benchmark_tokens_v2.json"),
    3: ("fugal-success-v3", "models_v3.json", "benchmark_tokens_v3.json"),
}

# Protocol v3's menu B (fugal-subnet v0.6.0, from finney block 9,531,000): menu A's 53 entries
# unchanged (same rows, prices and token means) plus 7 appended. A v3 head is built for one of
# the two menus and says which through its cost_profile_id; both are protocol 3. Menu B's
# table is a superset of menu A's, so it prices and calls every v3 head
# (routing_protocol.benchmark_costs_for: "priced at menu B's table").
MENU_B = {3: ("models_v3b.json", "benchmark_tokens_v3b.json")}


class ParityError(ValueError):
    """A head, reveal or table is not what it claims to be. Never caught to keep going."""


class LocalInputError(Exception):
    """THIS host's input is broken (its embeddings disagree with the subnet's, its pool file
    cannot be read): not a fact about the head. Never filed as a refusal of a head; the
    follower exits 2 and fails loudly, because the server reads the same backbone."""


class ShortOf(str):
    """A parity_verdict reason that only says too few questions could be checked YET (a
    later reveal adds more): retry, not a refusal."""


# ---- pinned tables ------------------------------------------------------------
def _source():
    with open(os.path.join(SUBNET_DATA, "SOURCE.json"), encoding="utf-8") as f:
        return json.load(f)


def _pinned(name):
    """Path to a pinned subnet file, after checking its sha256 against SOURCE.json."""
    path = os.path.join(SUBNET_DATA, name)
    expected = _source()["files"][name]["sha256"]
    if success.file_hash(path) != expected:
        raise ParityError(f"data/subnet/{name} does not match its pinned sha256; it was edited "
                          f"or its line endings were rewritten. Restore it from git.")
    return path


def _json(name):
    with open(_pinned(name), encoding="utf-8") as f:
        return json.load(f)


def price_table_path(version):
    return _pinned(PROTOCOLS[_version(version)][1])


def price_table(version):
    """{model_id: (usd per input token, usd per output token)} pinned for this protocol."""
    return {r["id"]: (r["in"] / 1e6, r["out"] / 1e6) for r in _json(PROTOCOLS[_version(version)][1])}


def menu(version):
    """The protocol's global model index space: its model ids, sorted (as in every reveal)."""
    return sorted(price_table(version))


def manifest(version):
    return _json(PROTOCOLS[_version(version)][2])


def manifests(version):
    """Every token manifest a head of this protocol may be built against (menu A first)."""
    out = [manifest(version)]
    if _version(version) in MENU_B:
        out.append(_json(MENU_B[version][1]))
    return out


def serving_table_path(version):
    """The price/request table a head of this protocol is served with: menu B's for v3 (a
    superset of menu A's, row for row identical on menu A's entries), else the protocol's."""
    version = _version(version)
    return _pinned(MENU_B[version][0]) if version in MENU_B else price_table_path(version)


def serving_price_table(version):
    with open(serving_table_path(version), encoding="utf-8") as f:
        return {r["id"]: (r["in"] / 1e6, r["out"] / 1e6) for r in json.load(f)}


def menu_b(version):
    """Menu B's index space as every menu-B reveal lists it: menu A sorted, then the added
    entries sorted (routing_protocol.models_for_protocol), so menu A rows keep their index."""
    a = menu(version)
    with open(_pinned(MENU_B[_version(version)][0]), encoding="utf-8") as f:
        added = sorted({r["id"] for r in json.load(f)} - set(a))
    return a + added


def routing_identity(version):
    """The `routing_protocol` hash a validator stamps into every reveal of this protocol
    (fugal_subnet/routing_protocol.py::identity / identity_v2). Equal hashes mean the reveal
    was scored under exactly the contract, profile, lambda, manifest and prices pinned here."""
    name, prices, tokens = PROTOCOLS[_version(version)]
    return success.digest({"protocol": name, "contract": success.CONTRACT,
                           "profile": success.PROFILE_ID, "lambda": BENCHMARK_LAMBDA,
                           "tokens": success.file_hash(_pinned(tokens)),
                           "prices": success.file_hash(_pinned(prices))})


def _version(version):
    if version not in PROTOCOLS:
        raise ParityError(f"unknown subnet protocol {version!r}; known: {sorted(PROTOCOLS)}")
    return version


# ---- what a head is -------------------------------------------------------------
def protocol_of(z):
    """The subnet protocol a validated success head was built for, from its cost_profile_id.

    Raises ParityError for a head whose token manifest is not one of the pinned ones (a
    superseded manifest, a synthetic test head, or a different subnet). Never guesses."""
    cpid = success.scalar(z, "cost_profile_id")
    for version in PROTOCOLS:
        if any(success.digest(m) == cpid for m in manifests(version)):
            return version
    raise ParityError(
        f"head cost_profile_id {cpid[:16]}... matches no pinned subnet token manifest "
        f"(known: " + ", ".join(f"v{v}={success.digest(manifest(v))[:16]}" for v in PROTOCOLS)
        + "). Refusing to guess which menu and prices it was scored under.")


def protocol_of_path(path):
    """protocol_of() for a file, or None when it is not a success head at all (a legacy
    v1/v2 core head, which keeps its own price sheet). Invalid success heads raise."""
    with open(path, "rb") as f:
        z = success.read_archive(f.read(success.MAX_BYTES + 1))
    if "contract" not in z:
        return None
    return protocol_of(success.validate_head(z))


def benchmark_costs(z, version):
    """Per-row estimated dollars per query exactly as the subnet benchmark computes them:
    the head's token means, checked equal to the reviewed manifest, at the pinned prices."""
    last = None
    for m in manifests(version):
        try:
            success.check_manifest(z, m, deployable=True)
            break
        except ValueError as e:
            last = e
    else:
        raise last
    return success.estimated_cost(z, serving_price_table(version))


def benchmark_picks(z, H, version):
    """Row index the subnet's harness would route each embedding in H to."""
    p = success.predictions(z["W"], z["b"], H)
    return success.rank(p, benchmark_costs(z, version), BENCHMARK_LAMBDA)[:, 0]


def load_head_bytes(data):
    """Raw .npz bytes -> validated success arrays (pickle disabled, bounded)."""
    z = success.read_archive(data)
    if "contract" not in z:
        raise ParityError("not a subnet head: no `contract` member (a legacy core head?)")
    return success.validate_head(z)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


# ---- reveals --------------------------------------------------------------------
GCS = "https://storage.googleapis.com"
USER_AGENT = "fugal-core"


def http_get(url, limit, timeout=30.0, opener=None):
    """One public GET, at most `limit` bytes (more is an error, never a truncation), with a
    timeout. `opener` replaces urllib.request.urlopen (tests). Raises on any failure;
    urllib.error.HTTPError (an OSError) carries the status, e.g. 404 for a missing object."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with (opener or urllib.request.urlopen)(req, timeout=timeout) as r:
        data = r.read(int(limit) + 1)
    if len(data) > int(limit):
        raise ValueError(f"response larger than {int(limit)} bytes")
    return bytes(data)


def read_reveal(source):
    """A reveal from a local path or an http(s) URL (public GCS reads are free). Returns
    (reveal dict, sha256 of its bytes)."""
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "fugal-core-parity"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
    else:
        with open(source, "rb") as f:
            raw = f.read()
    return json.loads(raw.decode("utf-8")), sha256_bytes(raw)


def reveal_protocol(reveal):
    """Protocol version a reveal declares (v1 reveals predate the field), checked against
    what the validator stamped into it.

    Every reveal's top-level `routing_protocol` is the v1 identity, by design: subnet hashes
    it into v1 reveals and frames and deliberately did not fold v2 into it
    (routing_protocol.py, "identity() above is deliberately unchanged"). A v2 reveal binds
    its price table through environment.epoch.price_table_v2 instead. The v2 token manifest
    is not stamped; a head's own cost_profile_id binds it (protocol_of), and the TEE refuses
    a head whose means disagree with the manifest its image pins."""
    eid = reveal.get("epoch_id")
    version = int(reveal.get("protocol_version") or 1)
    _version(version)
    if reveal.get("routing_protocol") != routing_identity(1):
        raise ParityError(
            f"reveal {eid} routing_protocol {str(reveal.get('routing_protocol'))[:16]} != the v1 "
            f"identity of data/subnet/ ({routing_identity(1)[:16]}): scored under other tables.")
    if version == 2:
        stamped = ((reveal.get("environment") or {}).get("epoch") or {}).get("price_table_v2")
        pinned = success.file_hash(price_table_path(2))
        if stamped != pinned:
            raise ParityError(f"reveal {eid} price_table_v2 {str(stamped)[:16]} != pinned "
                              f"data/subnet/models_v2.json {pinned[:16]}")
    models = list(reveal.get("models") or [])
    if version in MENU_B and models == menu_b(version):
        epoch = (reveal.get("environment") or {}).get("epoch") or {}
        for key, name in (("menu_v3b", MENU_B[version][0]), ("tokens_v3b", MENU_B[version][1])):
            if epoch.get(key) != success.file_hash(_pinned(name)):
                raise ParityError(f"reveal {eid} {key} {str(epoch.get(key))[:16]} != pinned "
                                  f"data/subnet/{name}")
        return version
    if models != menu(version):
        raise ParityError(f"reveal {eid} model list is not the pinned v{version} menu")
    return version


def scored_questions(reveal):
    """(question_ids, prompts) in the order routing_decisions uses: sorted by question id
    (validator._extract_routing_decisions sorts scored results by question_id)."""
    rows = sorted(reveal["questions"], key=lambda q: q["question_id"])
    return [q["question_id"] for q in rows], [q["prompt"] for q in rows]


def uids_for_hash(reveal, head_hash):
    return sorted((int(u) for u, h in (reveal.get("head_hashes") or {}).items() if h == head_hash))


@dataclass
class Parity:
    epoch_id: str
    uid: int | None                                  # v4: None when the holder was not verified
    protocol: int
    n: int
    mismatches: list = field(default_factory=list)   # dicts, one per disagreeing question
    min_gap: float = float("inf")                    # smallest top-1 vs top-2 utility gap seen
    # v5.1 exams (run_parity_v5 with the root's exam embeddings): `n` and `mismatches` are the
    # picks on the subnet's own rows (exact); the rest is this host's own embedding path,
    # checked on the questions it can embed (not remixed, in the pool).
    emb_sha256: str | None = None                    # the exam embeddings parity read, or None
    own_n: int = 0                                   # questions this host embedded itself
    own_max_abs: float = 0.0                         # largest |own - published| element
    tolerated: list = field(default_factory=list)    # own-row near-ties (dicts with margins)

    @property
    def ok(self):
        return self.n > 0 and not self.mismatches


# Parity on a v5.1 exam (run_parity_v5 with `exam_rows`). The pick is checked EXACTLY on the
# subnet's own embedding bytes, for every exam question. This host's backbone is then
# checked on the questions it can embed from the pool (not remixed): its rows must agree with
# the root's under the subnet's own rule (reveal_v5.rows_agree), and its picks must equal the
# published ones, except a pick that differs where the two entries' utilities ON THE ROOT'S
# ROWS are within NEAR_TIE_UNITS odds steps (1/10,000 each).
#
# Why 2 steps: measured on finney e00026800-e00026811 (488 holder picks this box checked),
# the box's rows of the same text differ from the root's by at most 4.8e-7 per element and
# move a head's logit by at most 8.5e-7, while the odds grid's logit thresholds are at least
# 4e-4 apart. So noise of that size moves an entry's integer odds by at most one step, and a
# pick can flip only between two entries within two steps of each other. Anything wider is
# not noise of the measured kind (it would need ~470x more) and refuses.
NEAR_TIE_UNITS = 2
NEAR_TIE_MAX_SHARE = 0.02          # at most 2% of the own-row questions may be near-ties
MIN_EXAM_QUESTIONS = 50            # exact picks on the subnet's rows, over all reveals
MIN_OWN_QUESTIONS = 16             # questions this host embedded itself, over all reveals


def parity_verdict(results, *, min_questions=MIN_EXAM_QUESTIONS, min_own=MIN_OWN_QUESTIONS,
                   max_share=NEAR_TIE_MAX_SHARE):
    """None when `results` (Parity, one per reveal) show the head picks as the subnet picked,
    else the reason it does not. Any mismatch on the subnet's own rows, or on this host's rows
    beyond a near-tie, fails; so do too few questions, and more own-row near-ties than
    `max_share` of the own-row questions (rounded down)."""
    if not results:
        return "no reveal could be checked"
    bad = [r for r in results if r.mismatches]
    if bad:
        return (f"parity FAILED on {len(bad)} reveal(s); first: {bad[0].mismatches[:3]}")
    n = sum(r.n for r in results)
    if n < min_questions:
        return ShortOf(f"only {n} picks checked; parity needs at least {min_questions}")
    exam = [r for r in results if r.emb_sha256]
    if exam:
        own = sum(r.own_n for r in exam)
        if own < min_own:
            return ShortOf(f"only {own} questions this host could embed itself (not remixed, "
                           f"in the pool); its embeddings need at least {min_own}")
        tol = [t for r in exam for t in r.tolerated]
        allowed = int(max_share * own)
        if len(tol) > allowed:
            return (f"{len(tol)} near-tie pick(s) on this host's own embeddings, more than "
                    f"{allowed} ({max_share:.0%} of {own}); first: {tol[:3]}")
    return None


def compare(reveal, uid, models, W, b, mean_cost, lam, H):
    """Core's picks (from the SERVING head: models, W, b, mean_cost, lam as load_head returns
    them) on the reveal's scored questions vs routing_decisions[uid]. H is aligned to
    scored_questions(reveal)."""
    version = reveal_protocol(reveal)
    qids, _ = scored_questions(reveal)
    expected = (reveal.get("routing_decisions") or {}).get(str(uid))
    if expected is None:
        raise ParityError(f"reveal {reveal.get('epoch_id')} has no routing_decisions for uid {uid}")
    if len(expected) != len(qids) or H.shape[0] != len(qids):
        raise ParityError(f"uid {uid}: {len(expected)} decisions, {len(qids)} questions, "
                          f"{H.shape[0]} embeddings; they must be equal")
    global_ids = list(reveal["models"])
    p = success.predictions(W, b, H)
    order = success.rank(p, mean_cost, lam)
    util = np.round((p - lam * np.asarray(mean_cost, dtype=np.float64)) / success.QUANTUM) * success.QUANTUM
    out = Parity(str(reveal.get("epoch_id")), int(uid), version, len(qids))
    for i, qid in enumerate(qids):
        mine = models[int(order[i, 0])]
        if len(models) > 1:
            out.min_gap = min(out.min_gap, float(util[i, order[i, 0]] - util[i, order[i, 1]]))
        theirs = global_ids[int(expected[i])] if 0 <= int(expected[i]) < len(global_ids) else None
        if mine != theirs:
            u = {m: float(util[i, j]) for j, m in enumerate(models)}
            out.mismatches.append({"question_id": qid, "core": mine, "reveal": theirs,
                                   "core_utility": u.get(mine), "reveal_utility": u.get(theirs)})
    return out


SERVING_OVERRIDES = ("FUGAL_PRICES", "FUGAL_LAMBDA", "FUGAL_MODELS")


def serving_head(path):
    """The head exactly as `python -m fugal --serve` loads it with no overrides: the price
    sheet prices_path_for() picks, every model, the head's own lambda. Operator overrides
    (FUGAL_PRICES / FUGAL_LAMBDA / FUGAL_MODELS) are set aside for the duration, because
    parity is a claim about the default deployment; each of them can change picks."""
    from fugal import router
    saved = {k: os.environ.pop(k) for k in SERVING_OVERRIDES if k in os.environ}
    try:
        prices_path = router.prices_path_for(path)
        head = router.load_head(path, router.load_prices(prices_path)[0])
    finally:
        os.environ.update(saved)
    return head, prices_path


def run_parity(head_path, reveals, embed):
    """Parity for one head over (source, reveal) pairs, for every uid that served its hash.

    Returns (results, problems): Parity objects, and strings for pairs that could not be
    checked at all (each one is a failure, not a skip). `embed` maps a list of prompts to an
    (n, 1024) array (Embedder)."""
    with open(head_path, "rb") as f:
        data = f.read()
    head_hash = sha256_bytes(data)
    z = load_head_bytes(data)
    version = protocol_of(z)
    head, _ = serving_head(head_path)
    problems, results = [], []
    expected_cost = benchmark_costs(z, version)
    if head.models != [str(m) for m in z["models"]] or not np.array_equal(head.mean_cost, expected_cost):
        problems.append("serving costs differ from the subnet benchmark costs for this head")
    if head.lam != BENCHMARK_LAMBDA:
        problems.append(f"head lam={head.lam:g}; the subnet scores at lam={BENCHMARK_LAMBDA:g}, so "
                        f"served picks would differ from scored picks")
    for source, reveal in reveals:
        uids = uids_for_hash(reveal, head_hash)
        if not uids:
            continue
        try:
            rv = reveal_protocol(reveal)
        except ParityError as e:
            problems.append(f"{source}: {e}")
            continue
        if rv != version:
            problems.append(f"{source}: reveal is protocol v{rv}, head is v{version}")
            continue
        _, prompts = scored_questions(reveal)
        H = embed(prompts)
        for uid in uids:
            results.append(compare(reveal, uid, head.models, head.W, head.b,
                                   head.mean_cost, head.lam, H))
    return results, problems, head_hash, version


# ---- protocol v4 parity -------------------------------------------------------------------
# A v4 reveal (protocol_version 4) names the menu its epoch ran on (`menu: {epoch, hash,
# source}`, rebuilt by menu_v4.MenuStore.for_reveal); its `models` are that menu's entry ids
# in the menu's order. The seat holder answers no scored question (it is paid on its
# exploration), so it has no routing decisions of its own. Instead every validator computes
# the holder's pick on each question of the epoch's challenge list and publishes them:
#
#   picks_v4.list          [[question_id, category], ...]   the challenge list, 1,000
#   picks_v4.holder_picks  {"head": sha256, "picks": base64}  one little-endian int8 per list
#                          question: index into `models`, -1 for no pick; {} with no holder
#
# (fugal-subnet picks_v4.holder_picks_doc / picks_from_doc; the picks are
# picks_v4.challenge_picks: the exact v4 pick over the menu's full entries.) Prompts are
# published for the scored slice only (`questions`, the list's first questions), so parity
# is checked on every list question whose prompt the reveal carries.
_B64 = re.compile(r"[A-Za-z0-9+/]*={0,2}")
MAX_LIST = 1000                         # config.CHALLENGE_LIST_SIZE_V4


def holder_picks(reveal):
    """(head sha256, [(question_id, entry id or None), ...] in list order) from a v4 reveal's
    `picks_v4.holder_picks`, or None when it names no holder. ParityError for a block that
    is not one (the decoder is picks_v4.picks_from_doc's, strictly)."""
    eid = reveal.get("epoch_id")
    block = reveal.get("picks_v4")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ParityError(f"reveal {eid}: picks_v4 is not an object")
    doc = block.get("holder_picks")
    if doc in (None, {}):
        return None
    if not isinstance(doc, dict) or sorted(doc) != ["head", "picks"]:
        raise ParityError(f"reveal {eid}: picks_v4.holder_picks is not {{head, picks}}")
    head, text = doc["head"], doc["picks"]
    if not isinstance(head, str) or not _HEX64_RE.fullmatch(head):
        raise ParityError(f"reveal {eid}: picks_v4.holder_picks names no head hash")
    lst = block.get("list")
    if (not isinstance(lst, list) or len(lst) > MAX_LIST
            or not all(isinstance(x, list) and len(x) == 2 and all(isinstance(y, str) for y in x)
                       for x in lst)
            or len({x[0] for x in lst}) != len(lst)):
        raise ParityError(f"reveal {eid}: picks_v4.list is not distinct [question id, category] pairs")
    if not isinstance(text, str) or len(text) > 4 * MAX_LIST or not _B64.fullmatch(text):
        raise ParityError(f"reveal {eid}: picks_v4.holder_picks.picks is not base64")
    try:
        raw = base64.b64decode(text, validate=True)
    except ValueError as e:
        raise ParityError(f"reveal {eid}: picks_v4.holder_picks.picks: {e}") from None
    models = list(reveal.get("models") or [])
    picks = np.frombuffer(raw, dtype="<i1").tolist()
    if len(picks) != len(lst):
        raise ParityError(f"reveal {eid}: {len(picks)} holder picks for {len(lst)} list questions")
    out = []
    for (qid, _cat), i in zip(lst, picks, strict=True):
        if i < -1 or i >= len(models):
            raise ParityError(f"reveal {eid}: a holder pick names no model of the reveal")
        out.append((qid, None if i == -1 else models[i]))
    return head, out


def holder_of(reveal):
    """The head hash a v4 reveal publishes the holder's picks for, or None (never raises)."""
    try:
        got = holder_picks(reveal)
    except ParityError:
        return None
    return got[0] if got else None


def reveal_protocol_v4(reveal, menu):
    """Check a v4 reveal against the menu it names (already rebuilt from its source)."""
    eid = reveal.get("epoch_id")
    if int(reveal.get("protocol_version") or 1) != 4:
        raise ParityError(f"reveal {eid} is protocol v{reveal.get('protocol_version') or 1}, not v4")
    if reveal.get("routing_protocol") != routing_identity(1):
        raise ParityError(f"reveal {eid} routing_protocol {str(reveal.get('routing_protocol'))[:16]} "
                          f"is not the identity every reveal carries")
    if list(reveal.get("models") or []) != list(menu.ids()):
        raise ParityError(f"reveal {eid} model list is not the entry list of menu {menu.hash[:16]}")
    return 4


def serving_head_v4(path, menu, protocol=4):
    """The v4 (or v5) head exactly as the server loads it on this menu with no overrides."""
    from fugal import router
    saved = {k: os.environ.pop(k) for k in SERVING_OVERRIDES if k in os.environ}
    try:
        return router.load_head_v4(path, menu, protocol=protocol)
    finally:
        os.environ.update(saved)


def run_parity_v4(head_path, reveals, embed, menu_for):
    """run_parity for a protocol v4 head: on every (source, reveal) that publishes this head's
    picks as the seat holder's, the serving path's pick (router.load_head_v4 +
    menu_v4.ranked, as Fugal.route) on the menu the reveal ran on equals the published pick,
    for every list question whose prompt the reveal carries.

    `menu_for(reveal)` returns that menu (menu_v4.MenuStore.for_reveal). Returns
    (results, problems, head_hash, 4) like run_parity."""
    from fugal import menu_v4
    with open(head_path, "rb") as f:
        data = f.read()
    head_hash = sha256_bytes(data)
    head_v2.load_v4(data)                  # format 1 or 2 (fugal/head_v2.py)
    results, problems = [], []
    for source, reveal in reveals:
        try:
            published = holder_picks(reveal)
        except ParityError as e:
            problems.append(f"{source}: {e}")
            continue
        if published is None or published[0] != head_hash:
            continue
        try:
            menu = menu_for(reveal)
            reveal_protocol_v4(reveal, menu)
            head = serving_head_v4(head_path, menu)
        except (ParityError, menu_v4.MenuError) as e:
            problems.append(f"{source}: {e}")
            continue
        except SystemExit as e:                  # load_head_v4: no row on this menu
            problems.append(f"{source}: {e}")
            continue
        if head.lam != BENCHMARK_LAMBDA:
            problems.append(f"{source}: served lambda {head.lam:g} is not the benchmark's 1")
            continue
        prompts = {q.get("question_id"): q.get("prompt") for q in reveal.get("questions") or []
                   if isinstance(q, dict)}
        checked = [(q, p) for q, p in published[1] if isinstance(prompts.get(q), str)]
        if not checked:
            problems.append(f"{source}: no question of its challenge list has a published prompt")
            continue
        H = embed([prompts[q] for q, _ in checked])
        uids = uids_for_hash(reveal, head_hash)
        results.append(compare_v4(reveal, uids[0] if uids else None, head, menu, checked, H))
    return results, problems, head_hash, 4


def reveal_protocol_v5(reveal):
    """A v5 reveal's picks name entry ids directly (no index into `models`): only the
    protocol is checked; the menu is the one its `menu` field names."""
    eid = reveal.get("epoch_id")
    if int(reveal.get("protocol_version") or 1) != 5:
        raise ParityError(f"reveal {eid} is protocol v{reveal.get('protocol_version') or 1}, not v5")
    return 5


def run_parity_v5(head_path, reveals, embed, menu_for, texts, exam_rows=None, spec_menu=None):
    """run_parity_v4 for protocol v5: on every (source, reveal) whose exam spec publishes this
    head's picks as the seat holder's (fugal/reveal_v5.py), the serving path's pick at the
    head's OWN lam (router.load_head_v4(protocol=5) + menu_v4.ranked, as Fugal.route) on the
    menu the exam was picked on equals the published pick. The menu must also price every
    entry exactly as the reveal's exam_costs_v5 (when it publishes them).

    Which menu: `spec_menu(reveal)` when given (the land/follow path: reveal_v5.spec_menu_epoch,
    the next reveal's menu from v5.1.1), else `menu_for(reveal)` (the reveal's own; the rule
    before v5.1.1). Which embeddings: for a spec that names its exam embeddings (`emb`, v5.1)
    and with `exam_rows(exam epoch, sha256) -> (qids, rows)` given, the subnet's own rows, for
    EVERY exam question; then `embed` (this host's backbone) on the questions it can embed
    (in `texts`, not remixed), checked as parity_verdict says (agreement, near-ties).
    Otherwise `embed` of the pool's route texts, exactly, as before v5.1.
    `menu_for(reveal)` is menu_v4.MenuStore.for_reveal. Returns (results, problems, head_hash, 5)."""
    from fugal import menu_v4, reveal_v5
    with open(head_path, "rb") as f:
        data = f.read()
    head_hash = sha256_bytes(data)
    head_v2.load_v4(data)                  # format 1 or 2 (fugal/head_v2.py)
    results, problems = [], []
    for source, reveal in reveals:
        try:
            published = reveal_v5.holder_picks(reveal, texts)
        except ParityError as e:
            problems.append(f"{source}: {e}")
            continue
        if published is None or published[0] != head_hash:
            continue
        _, picks, prompts, view = published
        try:
            menu = spec_menu(reveal) if spec_menu is not None else menu_for(view)
            reveal_protocol_v5(reveal)
            costs = reveal_v5.costs_of(reveal)
            if costs is not None and costs != reveal_v5.menu_costs_nd(menu):
                raise ParityError(f"the menu {menu.hash[:16]} does not price the entries as the "
                                  f"reveal's {reveal_v5.COSTS_KEY} (the exam's pick costs)")
            head = serving_head_v4(head_path, menu, protocol=5)
        except (ParityError, menu_v4.MenuError) as e:
            problems.append(f"{source}: {e}")
            continue
        except SystemExit as e:                  # load_head_v4: no row, or a bad lam
            problems.append(f"{source}: {e}")
            continue
        uids = uids_for_hash(reveal, head_hash)
        uid = uids[0] if uids else None
        try:
            spec = reveal_v5.spec_of(reveal)
            emb = reveal_v5.emb_hash(spec)
            remixed = reveal_v5.remixed(spec)
        except ParityError as e:
            problems.append(f"{source}: {e}")
            continue
        if emb is not None and exam_rows is not None:
            try:
                qids, rows = exam_rows(spec["epoch"], emb)
            except ParityError as e:
                problems.append(f"{source}: {e}")
                continue
            at = {q: i for i, q in enumerate(qids)}
            missing = [q for q, _ in picks if q not in at]
            if missing:
                problems.append(f"{source}: the exam embeddings have no row for {len(missing)} "
                                f"exam question(s), e.g. {missing[0]}")
                continue
            out = compare_v4(reveal, uid, head, menu, picks, rows[[at[q] for q, _ in picks]])
            out.protocol, out.emb_sha256 = 5, emb
            own = [(q, p) for q, p in picks if q not in remixed and isinstance(prompts.get(q), str)]
            if own:
                mine = embed([prompts[q] for q, _ in own])
                theirs = rows[[at[q] for q, _ in own]]
                why = reveal_v5.rows_agree(mine, theirs)
                if why:
                    raise LocalInputError(
                        f"this host's embeddings are not the subnet's on {reveal.get('epoch_id')} "
                        f"({why}): check the backbone and the pool file (the server embeds with "
                        f"the same backbone)")
                own_check(out, head, menu, own, mine, theirs)
            results.append(out)
            continue
        checked = [(q, p) for q, p in picks if isinstance(prompts.get(q), str)]
        if not checked:
            problems.append(f"{source}: no exam question of the holder's picks is in the v5 pool given")
            continue
        H = embed([prompts[q] for q, _ in checked])
        out = compare_v4(reveal, uid, head, menu, checked, H)
        out.protocol = 5
        results.append(out)
    return results, problems, head_hash, 5


def own_check(out, head, menu, checked, mine, theirs):
    """This host's picks on its own rows `mine` against the published picks of `checked`
    ((question id, published pick), aligned with `mine` and with the root's rows `theirs`),
    recorded on `out` (a Parity): own_n, own_max_abs, and for each pick that differs either a
    tolerated near-tie (the two entries' utilities on the root's rows are within
    NEAR_TIE_UNITS odds steps) or a mismatch."""
    from fugal import menu_v4
    mlp = getattr(head, "mlp", None)       # a format-2 head: W and b are not its weights
    out.own_n += len(checked)
    if len(checked):
        out.own_max_abs = max(out.own_max_abs, float(np.max(np.abs(
            np.asarray(mine, dtype=np.float64) - np.asarray(theirs, dtype=np.float64)))))
    for i, (qid, theirs_pick) in enumerate(checked):
        order = menu_v4.ranked(head.W, head.b, head.models, menu, mine[i], lam=head.lam,
                               mlp=mlp)
        pick = order[0][0] if order else None
        if pick == theirs_pick:
            continue
        root = {e: u for e, _, u in menu_v4.ranked(head.W, head.b, head.models, menu, theirs[i],
                                                   lam=head.lam, mlp=mlp)}
        steps = near_tie_steps(root, theirs_pick, pick)
        rec = {"question_id": qid, "core": pick, "reveal": theirs_pick, "root_margin_steps": steps}
        if steps is not None and steps <= NEAR_TIE_UNITS:
            out.tolerated.append(rec)
        else:
            out.mismatches.append({**rec, "rows": "this host's"})


def near_tie_steps(root_utilities, published, mine):
    """How many odds steps (1/10,000) the published pick's utility exceeds this host's pick's,
    both computed on the ROOT's rows ({entry: exact utility}, menu_v4.ranked), as a float; None
    when either entry has no utility there or the published pick is not the better one (then
    the difference is not a near-tie of the subnet's pick but another pick)."""
    from fugal import head_odds
    if published not in root_utilities or mine not in root_utilities:
        return None
    gap = Fraction(root_utilities[published]) - Fraction(root_utilities[mine])
    if gap < 0:
        return None
    return float(gap * head_odds.ODDS_SCALE)


def compare_v4(reveal, uid, head, menu, checked, H):
    """The serving pick on each (question id, published pick) of `checked`; H aligned to it."""
    from fugal import menu_v4
    if H.shape[0] != len(checked):
        raise ParityError(f"{len(checked)} questions, {H.shape[0]} embeddings; they must be equal")
    out = Parity(str(reveal.get("epoch_id")), uid, 4, len(checked))
    for i, (qid, theirs) in enumerate(checked):
        order = menu_v4.ranked(head.W, head.b, head.models, menu, H[i], lam=head.lam,
                               mlp=getattr(head, "mlp", None))
        mine = order[0][0] if order else None
        if len(order) > 1:
            out.min_gap = min(out.min_gap, float(order[0][2] - order[1][2]))
        if mine != theirs:
            u = {e: float(v) for e, _, v in order}
            out.mismatches.append({"question_id": qid, "core": mine, "reveal": theirs,
                                   "core_utility": u.get(mine), "reveal_utility": u.get(theirs)})
    return out


# ---- the serving pointer ---------------------------------------------------------------
# scripts/follow_champion.py names the head to serve in a small JSON file, replaced
# atomically; the server reads it at start when FUGAL_HEAD_POINTER names it (and FUGAL_HEAD
# is unset). Paths in it are relative to the heads directory, `dir` (absolute) when present,
# else the pointer's own directory, and must be exactly `<head sha256>.npz` and, for
# protocol 4, `menus/<menu hash>.json`.
POINTER_VERSION = 1
POINTER_MAX_BYTES = 64 * 1024
_HEX64_RE = re.compile(r"[0-9a-f]{64}")


def read_pointer(path):
    """The pointer at `path` -> dict with absolute `head_path` (and `menu_path` for v4), or
    ParityError. The head file's sha256 is checked by the caller that loads it."""
    try:
        with open(path, "rb") as f:
            p = json.loads(f.read(POINTER_MAX_BYTES).decode("utf-8"))
    except (OSError, ValueError) as e:
        raise ParityError(f"head pointer {path} unreadable: {e}") from e
    if not isinstance(p, dict) or p.get("version") != POINTER_VERSION:
        raise ParityError(f"head pointer {path} is not a version-{POINTER_VERSION} pointer")
    sha = p.get("head_sha256")
    if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha) or p.get("head") != sha + ".npz":
        raise ParityError(f"head pointer {path}: `head` must be `<head_sha256>.npz`")
    base = p.get("dir", os.path.dirname(os.path.abspath(path)))
    if not isinstance(base, str) or not os.path.isabs(base):
        raise ParityError(f"head pointer {path}: `dir` must be an absolute path")
    out = dict(p, head_path=os.path.join(base, p["head"]), menu_path=None)
    if p.get("protocol") in (4, 5):
        mh = p.get("menu_hash")
        if (not isinstance(mh, str) or not _HEX64_RE.fullmatch(mh)
                or p.get("menu") != f"menus/{mh}.json"):
            raise ParityError(f"head pointer {path}: a v{p['protocol']} pointer names "
                              f"`menus/<menu_hash>.json`")
        out["menu_path"] = os.path.join(base, "menus", mh + ".json")
    return out


# ---- embeddings (the only part that needs torch) -----------------------------------
def default_backbone():
    return os.environ.get("FUGAL_MODEL") or os.path.join(REPO, "artifacts", "Qwen3-0.6B")


def default_parity_cache(repo=REPO, env=None):
    """Where the parity tools cache embeddings: FUGAL_PARITY_CACHE if set, else
    artifacts/parity_cache in the checkout, else (when the checkout cannot be written, as
    for a service user running against a root-owned install) the user's cache directory."""
    env = os.environ if env is None else env
    if env.get("FUGAL_PARITY_CACHE"):
        return env["FUGAL_PARITY_CACHE"]
    in_repo = os.path.join(repo, "artifacts", "parity_cache")
    probe = in_repo
    while not os.path.exists(probe):          # the nearest directory that exists decides
        probe = os.path.dirname(probe)
    if os.access(probe, os.W_OK | os.X_OK):
        return in_repo
    base = env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "fugal", "parity_cache")


class Embedder:
    """The serving router's own embedding path (FugalRouter with the success profile, one
    question per forward pass, exactly as Fugal.route() calls it), with a cache keyed on the
    profile and the ordered questions (success_contract.save_cache/load_cache)."""

    def __init__(self, model_dir=None, cache_dir=None, batch_size=1):
        self.model_dir = model_dir or default_backbone()
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self._router = None

    def _load(self):
        if self._router is None:
            from fugal.router import FugalRouter   # torch/transformers only from here on
            if not os.path.isdir(self.model_dir):
                raise ParityError(f"backbone not found: {self.model_dir} "
                                  f"(python scripts/fetch_backbone.py, or set FUGAL_MODEL)")
            self._router = FugalRouter(self.model_dir, success_profile=True)
        return self._router

    def __call__(self, prompts):
        path = None
        if self.cache_dir:
            path = os.path.join(self.cache_dir, success.cache_key(list(prompts))[:32] + ".hidden.npz")
            if os.path.exists(path):
                return success.load_cache(path, list(prompts))
        H = self._load().embed_questions(list(prompts), batch_size=self.batch_size)
        if path:
            # The cache only saves time: a directory this user cannot write must not stop
            # a parity check whose embeddings are already computed.
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
                success.save_cache(path, list(prompts), H)
            except OSError as e:
                print(f"  note: parity cache not written ({self.cache_dir}: {e.strerror}); "
                      f"pass --cache or set FUGAL_PARITY_CACHE", file=sys.stderr)
        return H
