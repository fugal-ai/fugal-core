#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
land_head.py — land a subnet champion head into core, or refuse and say why.

    python scripts/land_head.py HEAD.npz --sha256 <hex from the reveal's head_hashes> \
        --reveal https://storage.googleapis.com/fugal-reveals/70/e000NNNNN/reveal.json \
        [--reveal ...] [--mainnet-latest 6] [--check-openrouter] [--install-default]

Every step must pass, in order:

  1. sha256 of the file's bytes equals --sha256
  2. loads with pickle disabled, bounded, strictly validated (success_contract.validate_head)
  3. embedding profile_id and backbone_revision are the pinned ones
  4. cost_profile_id names a pinned subnet protocol (v2 unless --protocol 1), its token means
     equal the reviewed manifest, and every model is on that protocol's menu and priced
  5. lam is the subnet's benchmark lambda (1.0), so served picks are scored picks
  6. parity: on every given reveal that scored this hash, core's picks equal
     routing_decisions[uid] for every question (needs the pinned backbone; $0)

Protocol 4 (--protocol 4) replaces steps 2, 4, 5 and 6 by the v4 rules: the head passes
success_contract.validate_head_v4 (no token means or cost profile needed, up to 72 rows, W
and b little-endian float32 or float64); the given reveals that publish this head's picks as
the seat holder's (`picks_v4.holder_picks`) are protocol 4, and each one's menu is rebuilt
from the source its `menu` field names (fetched by hash from the reveal bucket, checked,
cached); the head has rows for full entries of the newest one (rows off it, and rows for
provisional entries, are never read; entries without a row are never picked); the head's
lam is not read (v4 picks at the benchmark lambda 1). Protocol 5 also accepts a format-2 head
(one hidden layer, fugal/head_v2.py: W1, b1, W2, b2 in place of W, b, each row of W1 and W2
within the subnet's hidden row-norm cap 3), routed with the validators' exact odds. Parity: on each such reveal's own menu,
core's pick equals the published holder pick on every challenge-list question whose prompt
the reveal carries. The newest menu is written beside the head as
<out-dir>/menus/<menu hash>.json, which FUGAL_MENU names.

Then it copies the head to artifacts/heads/<sha256>.npz (gitignored: miner heads are never
committed) with a landing record beside it, <sha256>.landed.json, which GET /health reports.
`--install-default` ALSO overwrites data/router_head.npz (+ data/router_head.landed.json);
without that flag the shipped head is never touched.

No worker calls. --check-openrouter reads the public model listing (no key, $0).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fugal import head_v2, menu_v4, reveal_v5, subnet, subnet_menu, success_contract as success, use_utf8  # noqa: E402
from fugal.router import landing_record_path  # noqa: E402

SHIPPED = os.path.join(REPO, "data", "router_head.npz")
OR_MODELS = "https://openrouter.ai/api/v1/models"


class Refused(Exception):
    pass


class Waiting(Refused):
    """Parity cannot be shown YET (an input the subnet publishes later is not published):
    not a refusal of the head; scripts/follow_champion.py tries again next run."""


def step(n, text):
    print(f"  [{n}] {text}", flush=True)


def openrouter_ids():
    req = urllib.request.Request(OR_MODELS, headers={"User-Agent": "fugal-land-head"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return {m["id"] for m in json.loads(r.read().decode("utf-8"))["data"]}


def off_menu(version, models):
    """The head's rows that name no entry a head of this protocol may carry. For v3 that is
    the served table, menu B: menu A's 53 entries plus the 7 it added, so a head built for
    either menu lands (its token means are still checked against that menu's own manifest)."""
    return sorted(set(models) - set(subnet.serving_price_table(version)))


def provider_models(version, models):
    """{the model id the worker call names: [the head's rows that call it]}. A v1/v2 row is
    the model id itself; a v3 row is `model@effort`, one way of calling a model, and what
    OpenRouter lists is the model."""
    version = int(version)
    rows = subnet_menu.load_menu(version) if version >= 3 else None
    out = {}
    for entry in models:
        api = subnet_menu.request_for(version, entry, 1, menu=rows)["model"] if rows else entry
        out.setdefault(api, []).append(entry)
    return out


def subnet_tables_commit():
    with open(os.path.join(subnet.SUBNET_DATA, "SOURCE.json"), encoding="utf-8") as f:
        return json.load(f)["commit"]


def core_commit():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def land(args, embed=None, menus=None):
    """Run every check; return the landing record. Raises Refused on the first failure.
    `menus` (protocol 4 only) is a menu_v4.MenuStore; by default one on --menu-cache that
    fetches from --bucket."""
    with open(args.head, "rb") as f:
        data = f.read()
    actual = subnet.sha256_bytes(data)
    if actual != args.sha256.lower():
        raise Refused(f"sha256 mismatch: file is {actual}, expected {args.sha256.lower()}")
    step(1, f"sha256 {actual}")
    if args.protocol in menu_v4.MENU_PROTOCOLS:
        return land_v4(args, data, actual, embed, menus)

    try:
        z = subnet.load_head_bytes(data)
    except ValueError as e:
        raise Refused(f"artifact rejected: {e}") from e
    step(2, f"loaded with pickle disabled: {len(z['models'])} models, W {z['W'].shape}")
    step(3, f"profile {success.scalar(z, 'profile_id')[:16]}... backbone "
            f"{success.scalar(z, 'backbone_revision')[:12]} (both pinned)")

    try:
        version = subnet.protocol_of(z)
        subnet.benchmark_costs(z, version)            # manifest identity + exact means
    except ValueError as e:
        raise Refused(str(e)) from e
    if version != args.protocol:
        raise Refused(f"head is protocol v{version}; expected v{args.protocol} (--protocol)")
    models = [str(m) for m in z["models"]]
    unknown = off_menu(version, models)
    if unknown:
        raise Refused(f"models not on the v{version} menu: {unknown}")
    if args.check_openrouter:
        called = provider_models(version, models)
        listed = openrouter_ids()
        missing = sorted(e for api, entries in called.items() if api not in listed for e in entries)
        if missing:
            raise Refused(f"not listed on OpenRouter today: {missing}")
    step(4, f"protocol v{version}; token means equal the reviewed manifest; models on menu"
            + ("; all listed on OpenRouter" if args.check_openrouter else ""))

    lam = float(z["lam"])
    if lam != subnet.BENCHMARK_LAMBDA:
        raise Refused(f"head lam={lam:g}; served picks would not be the scored picks (1.0)")
    step(5, "lam 1.0 (the benchmark lambda)")

    sources = list(args.reveal or [])
    if args.mainnet_latest:
        from verify_subnet_parity import mainnet_latest   # verify/ is on sys.path below
        sources += mainnet_latest(args.mainnet_latest)
    reveals = []
    for src in sources:
        reveal, rsha = subnet.read_reveal(src)
        reveals.append((src, reveal, rsha))
    scored = [(s, r, h) for s, r, h in reveals if subnet.uids_for_hash(r, actual)]
    if not scored:
        raise Refused("no given reveal scored this hash; parity cannot be shown, so it is not landed")
    embed = embed or subnet.Embedder(args.model, args.cache or None)
    results, problems, _, _ = subnet.run_parity(args.head, [(s, r) for s, r, _ in scored], embed)
    if problems:
        raise Refused("parity could not be established: " + "; ".join(problems))
    for r in results:
        print(f"      {r.epoch_id} uid {r.uid}: {r.n - len(r.mismatches)}/{r.n} picks equal")
    if not results or any(not r.ok for r in results):
        bad = [r for r in results if not r.ok]
        raise Refused(f"parity FAILED on {len(bad)} pair(s); first: {bad[0].mismatches[:3] if bad else 'none'}")
    step(6, f"parity: {len(results)} pair(s), {sum(r.n for r in results)} picks, all equal")

    # Provenance: the newest reveal that scored it names the epoch and uid.
    src, newest, rsha = max(scored, key=lambda t: str(t[1].get("epoch_id")))
    uids = subnet.uids_for_hash(newest, actual)
    uid = args.uid if args.uid is not None else uids[0]
    if uid not in uids:
        raise Refused(f"--uid {uid} did not serve this hash in {newest.get('epoch_id')} (uids {uids})")
    owners = ((newest.get("v2_state") or {}).get("owners") or {})
    hotkey = args.hotkey or owners.get(actual)
    return {
        "netuid": args.netuid, "epoch": newest.get("epoch_id"), "uid": uid, "hotkey": hotkey,
        "head_sha256": actual, "reveal_url": src, "reveal_sha256": rsha,
        "champion_event": (newest.get("champion") or {}).get("event"),
        "champion_hash": (newest.get("champion") or {}).get("champion"),
        "protocol": version, "profile_id": success.scalar(z, "profile_id"),
        "cost_profile_id": success.scalar(z, "cost_profile_id"),
        "backbone_revision": success.scalar(z, "backbone_revision"),
        "models": models, "lam": lam,
        "parity": [{"epoch": r.epoch_id, "uid": r.uid, "questions": r.n,
                    "equal": r.n - len(r.mismatches)} for r in results],
        "landed_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "core_commit": core_commit(),
        "subnet_tables_commit": subnet_tables_commit(),
    }


def read_sources(args):
    sources = list(args.reveal or [])
    if args.mainnet_latest:
        from verify_subnet_parity import mainnet_latest   # verify/ is on sys.path (main)
        sources += mainnet_latest(args.mainnet_latest)
    return [(src, *subnet.read_reveal(src)) for src in sources]


def menu_store(args):
    return menu_v4.MenuStore(args.menu_cache, bucket=args.bucket, netuid=args.netuid)


def _holder_v5(reveal):
    try:
        got = reveal_v5.holder_picks(reveal)
    except subnet.ParityError:
        return None
    return got[0] if got else None


def champion_event(reveal, proto):
    """The seat event of the reveal a head lands on: v4's `champion.event`, v5's
    `seat_v5.evidence.event` (fill, hold, take, ...)."""
    if proto == 4:
        return (reveal.get("champion") or {}).get("event")
    ev = (reveal.get(reveal_v5.SEAT_KEY) or {}).get("evidence")
    return ev.get("event") if isinstance(ev, dict) else None


def route_texts(args):
    """{qid: route_text} of the v5 pool --pool names (protocol 5 parity needs it)."""
    if not args.pool:
        raise subnet.LocalInputError("a v5 head's parity needs the v5 pool's route texts: --pool "
                                     "(FUGAL_V5_POOL), the pool file fugal-subnet "
                                     "scripts/build_pool_v5.py writes")
    try:
        return reveal_v5.load_route_texts(args.pool)
    except subnet.ParityError as e:
        # This host's file, not the head: a local error, never a refusal of the head.
        raise subnet.LocalInputError(f"the v5 pool file: {e}") from e


class SpecInputs:
    """What a v5 exam's picks were made on, read from the public reveal bucket (no key, $0):

    - the menu (`spec_menu(reveal)`): the menu of reveal_v5.spec_menu_epoch(spec epoch), which
      from v5.1.1 is the NEXT reveal's `menu` field (a given reveal of that epoch, else
      `<netuid>/<epoch id>/reveal.json` from the bucket); None while that reveal is not
      published;
    - the exam embeddings (`exam_rows(exam epoch, sha256)`): `<netuid>/emb/<exam epoch>.bin`,
      checked against the spec's `emb`, cached by hash under `<cache>/exam-emb/`.

    Network failures propagate (the caller says UNREACHABLE); so does a missing exam
    embeddings object, as a URLError naming it. A menu not in the store yet is Waiting (a
    later run retries). Bytes that are not what they must be are subnet.ParityError."""

    def __init__(self, menus, bucket, netuid, cache=None, given=(), opener=None, timeout=60.0):
        self.menus, self.bucket, self.netuid = menus, bucket, int(netuid)
        self.cache = os.path.join(cache, "exam-emb") if cache else None
        self.given = {r.get("epoch_id"): r for r in given if isinstance(r, dict)}
        self.opener = opener if opener is not None else getattr(menus, "opener", None)
        self.timeout = timeout

    def _get(self, key, limit):
        return subnet.http_get(f"{subnet.GCS}/{self.bucket}/{key}", limit, self.timeout, self.opener)

    def menu_reveal(self, reveal):
        """The reveal whose `menu` field is the menu `reveal`'s exam was picked on, or None."""
        spec = reveal_v5.spec_of(reveal)
        e = reveal_v5.spec_menu_epoch(spec["epoch"], reveal_v5.v5_1_1_first_epoch(self.netuid))
        eid = menu_v4.epoch_id(e)
        if eid == reveal.get("epoch_id"):
            return reveal
        if eid in self.given:
            return self.given[eid]
        import urllib.error
        try:
            raw = self._get(f"{self.netuid}/{eid}/reveal.json", 96 * 1024 * 1024)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        got = json.loads(raw.decode("utf-8"))
        if not isinstance(got, dict) or got.get("epoch_id") != eid:
            raise subnet.ParityError(f"the store's {eid} reveal does not say it is {eid}")
        self.given[eid] = got
        return got

    def spec_menu(self, reveal):
        src = self.menu_reveal(reveal)
        if src is None:
            raise Waiting(f"the reveal naming the menu {reveal.get('epoch_id')}'s exam was picked "
                          f"on is not published yet")
        try:
            return self.menus.for_reveal(src)
        except menu_v4.MenuUnavailable as e:
            raise Waiting(f"the menu {reveal.get('epoch_id')}'s exam was picked on is not in the "
                          f"store yet ({e})") from None

    def exam_rows(self, exam_epoch, sha):
        path = os.path.join(self.cache, sha + ".bin") if self.cache else None
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                try:
                    return reveal_v5.decode_exam_embeddings(f.read(reveal_v5.MAX_EMB_BYTES + 1), sha)
                except subnet.ParityError:
                    pass                                      # a bad cache file is no cache
        import urllib.error
        key = reveal_v5.emb_key(self.netuid, exam_epoch)
        try:
            data = self._get(key, reveal_v5.MAX_EMB_BYTES)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise urllib.error.URLError(
                    f"the exam embeddings gs://{self.bucket}/{key} (sha256 {sha[:16]}, named by the "
                    f"exam spec of epoch {int(exam_epoch)}) are not in the store") from None
            raise
        got = reveal_v5.decode_exam_embeddings(data, sha)
        if path:
            try:
                menu_v4.write_atomic(path, data)
            except OSError:
                pass
        return got


def land_v4(args, data, actual, embed, menus):
    """Steps 2-6 for a protocol v4 or v5 head (module docstring). v5 differs in where the
    holder's picks are published (the exam spec, fugal/reveal_v5.py), the menu they were
    picked on (the spec's), and the lambda: the head's own lam, in (0, HEAD_LAM_MAX_V5]."""
    proto = args.protocol
    if args.install_default:
        raise Refused(f"--install-default does not apply to a v{proto} head: it is served with its menu")
    try:
        z = head_v2.load_v4(data)
    except ValueError as e:
        raise Refused(f"artifact rejected as a v4 head: {e}") from e
    if head_v2.is_v2(z) and proto < 5:
        raise Refused("a format-2 (hidden-layer) head is a protocol v5 head; v4 lands linear heads only")
    rows = [str(m) for m in z["models"]]
    step(2, f"loaded with pickle disabled: {len(rows)} rows, {head_v2.shape_text(z)} "
            f"(v{proto} acceptance)")
    step(3, f"profile {success.scalar(z, 'profile_id')[:16]}... backbone "
            f"{success.scalar(z, 'backbone_revision')[:12]} (both pinned)")

    holder_of = subnet.holder_of if proto == 4 else _holder_v5
    source = "picks_v4.holder_picks" if proto == 4 else "the exam spec's holder picks"
    given = read_sources(args)
    scored = [(s, r, h) for s, r, h in given if holder_of(r) == actual]
    if not scored:
        raise Refused(f"no given reveal publishes this head's picks as the seat holder's "
                      f"({source}); parity cannot be shown, so it is not landed")
    older = [(s, r) for s, r, _ in scored if int(r.get("protocol_version") or 1) != proto]
    if older:
        raise Refused(f"{older[0][0]} is protocol v{older[0][1].get('protocol_version') or 1}; "
                      f"a v{proto} head lands on v{proto} reveals only")
    menus = menus or menu_store(args)
    src, newest, rsha = max(scored, key=lambda t: str(t[1].get("epoch_id")))
    view = newest if proto == 4 else reveal_v5.holder_picks(newest)[3]
    try:
        menu = menus.for_reveal(view)
    except menu_v4.MenuError as e:
        raise Refused(f"the menu of {newest.get('epoch_id')}: {e}") from e
    on_menu = [e for e in menu.full_ids() if e in rows]
    if not on_menu:
        raise Refused(f"no row for any full entry of menu {menu.hash[:16]} ({menu.epoch_id})")
    off = sorted(set(rows) - set(menu.ids()))
    waiting = [e for e in menu.ids() if e in rows and e not in on_menu]
    if args.check_openrouter:
        listed = openrouter_ids()
        missing = sorted(e for e in on_menu if menu.entry(e).model not in listed)
        if missing:
            raise Refused(f"not listed on OpenRouter today: {missing}")
    step(4, f"protocol v{proto}; menu {menu.hash[:16]} ({menu.epoch_id}): {len(on_menu)} of "
            f"{len(menu.full_ids())} full entries have a row (the rest are never picked)"
            + (f"; {len(waiting)} row(s) for provisional entries, not read until they are full"
               if waiting else "")
            + (f"; {len(off)} row(s) off the menu, ignored" if off else "")
            + ("; all listed on OpenRouter" if args.check_openrouter else ""))
    if proto == 4:
        step(5, f"lam {float(z['lam']):g} is not read under v4; picks at the benchmark lambda 1")
    else:
        try:
            lam5 = menu_v4.head_lam_v5(z["lam"])
        except ValueError as e:
            raise Refused(str(e)) from e
        step(5, f"lam {float(lam5):g}: the head's own price, as v5 scores its picks")

    embed = embed or subnet.Embedder(args.model, args.cache or None)
    pairs = [(s, r) for s, r, _ in scored]
    try:
        if proto == 4:
            results, problems, _, _ = subnet.run_parity_v4(args.head, pairs, embed, menus.for_reveal)
        else:
            texts = route_texts(args)
            inputs = SpecInputs(menus, args.bucket, args.netuid, args.cache or None,
                                given=[r for _, r, _ in given])
            # A reveal whose exam was picked on a menu not published yet (the newest reveal's,
            # from v5.1.1: the next reveal's) is checked on a later run; the others now.
            ready = [(s, r) for s, r in pairs if inputs.menu_reveal(r) is not None]
            if not ready:
                raise Waiting(f"the menu the exam of {pairs[0][1].get('epoch_id')} was picked on "
                              f"(the next reveal's) is not published yet; parity is checked when it is")
            later = len(pairs) - len(ready)
            results, problems, _, _ = subnet.run_parity_v5(
                args.head, ready, embed, menus.for_reveal, texts,
                exam_rows=inputs.exam_rows, spec_menu=inputs.spec_menu)
            if later:
                print(f"      ({later} newer reveal(s) wait for the next reveal's menu; not checked this run)")
    except (subnet.ParityError, ValueError) as e:
        raise Refused(f"parity could not be established: {e}") from e
    if problems:
        raise Refused("parity could not be established: " + "; ".join(problems))
    for r in results:
        line = f"      {r.epoch_id}: {r.n - len(r.mismatches)}/{r.n} picks equal the published holder picks"
        if r.emb_sha256:
            line += (f" on the subnet's exam embeddings ({r.emb_sha256[:16]}); this host's own "
                     f"embeddings of {r.own_n} unremixed questions within {r.own_max_abs:.2g} of "
                     f"them, {r.own_n - len(r.tolerated)}/{r.own_n} picks equal, "
                     f"{len(r.tolerated)} near-tie(s) tolerated"
                     + (f" {r.tolerated}" if r.tolerated else ""))
        print(line)
    why = (subnet.parity_verdict(results, min_questions=args.min_parity_questions,
                                 min_own=args.min_own_questions, max_share=args.near_tie_share)
           if proto == 5 else None)
    if why is None and (not results or any(not r.ok for r in results)):
        bad = [r for r in results if not r.ok]
        why = f"parity FAILED on {len(bad)} reveal(s); first: {bad[0].mismatches[:3] if bad else 'none'}"
    if isinstance(why, subnet.ShortOf):
        raise Waiting(f"{why}; a later reveal adds questions")
    if why:
        raise Refused(why)
    tol = sum(len(r.tolerated) for r in results)
    step(6, f"parity: {len(results)} reveal(s), {sum(r.n for r in results)} holder picks, all equal"
            + (f"; {tol} near-tie(s) on this host's own embeddings tolerated" if tol else ""))

    # The seat holder need not have been verified in the newest epoch (it stands for three):
    # its uid is the one that served the hash then, or none.
    uids = subnet.uids_for_hash(newest, actual)
    uid = args.uid if args.uid is not None else (uids[0] if uids else None)
    if uid is not None and uid not in uids:
        raise Refused(f"--uid {uid} did not serve this hash in {newest.get('epoch_id')} (uids {uids})")
    owners = ((newest.get("v2_state") or {}).get("owners") or {})
    return {
        "netuid": args.netuid, "epoch": newest.get("epoch_id"), "uid": uid,
        "hotkey": args.hotkey or owners.get(actual),
        "head_sha256": actual, "reveal_url": src, "reveal_sha256": rsha,
        "champion_event": champion_event(newest, proto),
        "champion_hash": (newest.get("champion") or {}).get("champion") if proto == 4
        else reveal_v5.holder_of(newest),
        "protocol": proto, "menu_hash": menu.hash, "menu_epoch": menu.epoch_id,
        "menu_view": menu.view_digest(),
        "profile_id": success.scalar(z, "profile_id"),
        "cost_profile_id": success.scalar(z, "cost_profile_id") if "cost_profile_id" in z else None,
        "backbone_revision": success.scalar(z, "backbone_revision"),
        "models": rows, "lam": float(z["lam"]),
        "parity": [{"epoch": r.epoch_id, "source": source, "questions": r.n,
                    "equal": r.n - len(r.mismatches),
                    **({"exam_embeddings": r.emb_sha256, "own_questions": r.own_n,
                        "own_max_abs": r.own_max_abs, "near_ties": r.tolerated}
                       if r.emb_sha256 else {})} for r in results],
        "landed_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "core_commit": core_commit(),
        "subnet_tables_commit": None,
    }


def write(args, record, menus=None):
    """Write the landed head (the bytes that were checked), its record and, for v4, its menu
    (read back from `menus`, the store land() used, else from --menu-cache). Each file is
    replaced atomically (a reader sees the old file or the new one); the head is written
    before the record that vouches for it."""
    with open(args.head, "rb") as f:
        data = f.read()
    if subnet.sha256_bytes(data) != record["head_sha256"]:
        raise Refused(f"{args.head} changed after it was checked")
    menu = None
    if record.get("protocol") in menu_v4.MENU_PROTOCOLS:
        store = menus if menus is not None and menus.cache_dir else menu_v4.MenuStore(args.menu_cache)
        menu = store.cached(record["menu_hash"])
        if menu is None:
            raise Refused(f"menu {record['menu_hash'][:16]} is no longer in {args.menu_cache}")
    text = json.dumps(record, indent=1).encode("utf-8")
    dest = os.path.join(args.out_dir, record["head_sha256"] + ".npz")
    menu_v4.write_atomic(dest, data)
    menu_v4.write_atomic(landing_record_path(dest), text)
    written = [dest, landing_record_path(dest)]
    if args.install_default:
        menu_v4.write_atomic(SHIPPED, data)
        menu_v4.write_atomic(landing_record_path(SHIPPED), text)
        written += [SHIPPED, landing_record_path(SHIPPED)]
    if menu is not None:
        menu_v4.MenuStore(os.path.join(args.out_dir, "menus")).keep(menu)
        written.append(os.path.join(args.out_dir, "menus", menu.hash + ".json"))
    return written


def build_parser():
    """land_head's arguments (scripts/follow_champion.py builds its landing from these)."""
    ap = argparse.ArgumentParser(prog="python scripts/land_head.py", description=__doc__.split("\n")[1])
    ap.add_argument("head")
    ap.add_argument("--sha256", required=True,
                    help="the head hash from the reveal (head_hashes; v4: champion.champion)")
    ap.add_argument("--reveal", action="append", help="reveal path or URL that scored it (repeatable)")
    ap.add_argument("--mainnet-latest", type=int, default=0, metavar="N")
    ap.add_argument("--pool", default=os.environ.get("FUGAL_V5_POOL"),
                    help="protocol 5: the v5 pool file (question ids -> route_text) parity reads "
                         "(FUGAL_V5_POOL)")
    ap.add_argument("--protocol", type=int, default=2,
                    choices=sorted(subnet.PROTOCOLS) + list(menu_v4.MENU_PROTOCOLS))
    ap.add_argument("--uid", type=int)
    ap.add_argument("--hotkey", help="owner hotkey, when the reveal does not name it (v1)")
    ap.add_argument("--netuid", type=int, default=70)
    ap.add_argument("--check-openrouter", action="store_true", help="public listing, no key, $0")
    ap.add_argument("--model", help="backbone dir (default FUGAL_MODEL or artifacts/Qwen3-0.6B)")
    ap.add_argument("--cache", default=subnet.default_parity_cache(REPO),
                    help="embedding cache dir ('' disables; default: artifacts/parity_cache, or "
                         "the user cache dir when the checkout is not writable)")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "artifacts", "heads"))
    ap.add_argument("--bucket", default="fugal-reveals",
                    help="v4: the public reveal bucket the menus are read from (no key, $0)")
    ap.add_argument("--menu-cache", default=None,
                    help="v4: where fetched menus are cached by hash (default: menus/ in the "
                         "parity cache)")
    ap.add_argument("--min-parity-questions", type=int, default=subnet.MIN_EXAM_QUESTIONS,
                    help="protocol 5: picks parity must check, over all reveals (default %(default)s)")
    ap.add_argument("--min-own-questions", type=int, default=subnet.MIN_OWN_QUESTIONS,
                    help="protocol 5 (v5.1 exams): questions this host must embed itself to check "
                         "its backbone against the subnet's rows (default %(default)s)")
    ap.add_argument("--near-tie-share", type=float, default=subnet.NEAR_TIE_MAX_SHARE,
                    help="protocol 5 (v5.1 exams): most own-row near-tie picks tolerated, as a "
                         "share of the own-row questions (default %(default)s)")
    ap.add_argument("--install-default", action="store_true",
                    help="ALSO overwrite data/router_head.npz. Never commit the result: miner "
                         "heads' licence is unresolved.")
    return ap


def main(argv=None, embed=None, menus=None):
    sys.path.insert(0, os.path.join(REPO, "verify"))
    args = build_parser().parse_args(argv)
    tmp = None
    if args.menu_cache is None:
        if args.cache:
            args.menu_cache = os.path.join(args.cache, "menus")
        else:
            import tempfile
            tmp = tempfile.TemporaryDirectory()
            args.menu_cache = tmp.name

    print(f"\n  landing {args.head}\n")
    try:
        record = land(args, embed, menus)
        written = write(args, record, menus)
    except Refused as e:
        print(f"\n  {'WAITING' if isinstance(e, Waiting) else 'REFUSED'}: {e}\n  Nothing was written.")
        return 2
    except subnet.LocalInputError as e:
        print(f"\n  LOCAL ERROR: {e}\n  Nothing was written.")
        return 2
    finally:
        if tmp is not None:
            tmp.cleanup()
    print(f"\n  LANDED head {record['head_sha256'][:16]}  epoch {record['epoch']}  uid {record['uid']}"
          f"  hotkey {record['hotkey'] or '(unknown)'}  protocol v{record['protocol']}")
    for w in written:
        print(f"    wrote {w}")
    menu_env = ""
    if record.get("protocol") in menu_v4.MENU_PROTOCOLS:
        menu_env = f" FUGAL_MENU={written[-1]}"
        if record["protocol"] != 4:
            menu_env += f" FUGAL_PROTOCOL={record['protocol']}"
    print(f"\n  Serve it:  FUGAL_HEAD={written[0]}{menu_env} python -m fugal --serve ...")
    print("  Next: python verify/gate_c.py --head", written[0], "(is it better? docs/EVALUATION.md)")
    if args.install_default:
        print("  data/router_head.npz now holds MINER bytes: do not commit it.")
    return 0


if __name__ == "__main__":
    use_utf8()
    sys.exit(main())
