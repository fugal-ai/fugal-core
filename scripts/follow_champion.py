#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
follow_champion.py — serve the subnet's current champion head, or keep serving and say why.

    python scripts/follow_champion.py [--heads-dir DIR] [--pointer FILE] [--dry-run]
    python scripts/follow_champion.py --rollback

One run, safe from a timer every few minutes (docs/FOLLOWING_THE_CHAMPION.md):

  1. list the public reveal bucket and read the newest published reveal (size and MD5 checked
     against the listing); its `champion.champion` is the seat holder's head hash;
  2. if that head is already served (and, under protocols 4 and 5, on a menu that routes and
     calls identically), stop: nothing to do;
  3. fetch the head by hash from `heads/<netuid>/<sha256>.npz` (size-bounded; not published
     yet: stop and try again next run) and check its sha256;
  4. fetch up to --parity-reveals recent reveals that scored it (protocol 4: that publish its
     picks as the seat holder's, `picks_v4.holder_picks`), and run exactly the checks
     scripts/land_head.py runs (its own functions): artifact, protocol, menu, lambda, and
     parity, the product's picks equal the reveal's (routing decisions; protocol 4: the
     holder picks every validator computes) on every question;
     protocol 5: the holder's picks published in the exam spec (fugal/reveal_v5.py), picked
     at the head's own lam, on the v5 pool's route texts (--pool); and, unless --gate off,
     seat evidence that shows the new holder WORSE than the head served now holds the
     switch (exit 0, "HELD"; checked again next run);
  5. write the landed head and its record to the heads directory, write a one-line rollback
     record naming the head served until now, and atomically replace the pointer
     (FUGAL_HEAD_POINTER) to name the new head.

It never restarts anything: after a switch it prints the command an operator's timer runs
(--restart-command). A head that fails any check is never switched to: the current head
keeps being served and the run exits non-zero with the reason.

Exit codes: 0 nothing to do, switched, not published yet (the head, or an input parity
needs), another run holds the lock, or following is on hold; 4 NOT SWITCHING: the champion's
head was refused (a check failed, e.g. parity) and the served head is kept, an expected state
(a unit lists 4 in SuccessExitStatus); 5 LAGGING: as 0 or 4, but the served head has lagged a
published seat holder for --lag-alert-hours (one `LAGGING:` line says so: alert on it);
1 the reveal is of a protocol this fugal-core does not serve (update it); 2 bad arguments, a
pointer/rollback record that cannot be read, or a local error; 3 the store could not be read
(network, timeout, a listing or reveal that is not one, or the time budget spent).

$0: public unauthenticated GETs of the reveal bucket and one local forward pass per scored
question (the pinned backbone, only when a new head is checked). No worker call, no key.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import datetime as dt
import fcntl
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import urllib.error
import urllib.parse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "verify"))

import land_head  # noqa: E402

from fugal import menu_v4, reveal_v5, subnet, success_contract as success, use_utf8  # noqa: E402

OK, REFUSED, USAGE, UNREACHABLE, NOT_SWITCHING, LAGGING = 0, 1, 2, 3, 4, 5
MAX_REVEAL_BYTES = 96 * 1024 * 1024     # fugal-subnet reveal_sync.MAX_REVEAL_BYTES
MAX_LISTING_BYTES = 8 * 1024 * 1024     # reveal_sync.MAX_LISTING_BYTES, per page
MAX_LISTING_PAGES = 50
STATE_NAME, LOCK_NAME, HOLD_NAME = "follow-state.json", ".follow.lock", "HOLD"
ROLLBACK_NAME, HISTORY_NAME = "rollback.json", "switches.jsonl"
_HEX64 = re.compile(r"[0-9a-f]{64}")


class Stop(Exception):
    """Ends a run: `code` is the exit code, `text` what is printed. `lag` says what the outcome
    means for the served head's lag behind the seat (Run.track_lag): "clear" (it serves the
    seat holder, switched to it, there is nothing it could serve yet, or it deliberately keeps
    the served head because the seat's evidence shows the holder worse: HELD), "lag" (the
    holder's head is published and not served), None (says nothing: BUSY, HOLD, a local
    error)."""

    def __init__(self, code, text, lag=None):
        super().__init__(text)
        self.code, self.text, self.lag = code, text, lag


class Budget(BaseException):
    """The time budget is spent (a BaseException, so no `except Exception` swallows it)."""


def now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def short(head):
    """A served head's name in messages: its hash prefix, or what serves without a pointer."""
    return head[:16] if head else "the configured head (no pointer yet)"


def env(name, default=None):
    return os.environ.get(name) or default


# ---- the store ----------------------------------------------------------------------------
class Store:
    """Bounded public GETs of the reveal bucket. `opener` replaces urlopen (tests)."""

    def __init__(self, bucket, netuid, timeout, opener=None):
        self.bucket, self.netuid, self.timeout, self.opener = bucket, int(netuid), timeout, opener

    def get(self, name, limit):
        return subnet.http_get(f"{subnet.GCS}/{self.bucket}/{name}", limit, self.timeout, self.opener)

    def list_reveals(self, start=None):
        """[(epoch index, epoch id, size, md5 hex or None)] of `<netuid>/e…/reveal.json`, oldest
        first. Names that are not exactly that are ignored (someone else chose them)."""
        prefix = f"{self.netuid}/e"
        pat = re.compile(rf"{self.netuid}/(e\d{{8,12}})/reveal\.json")
        out, token = {}, ""
        for _ in range(MAX_LISTING_PAGES):
            q = {"prefix": prefix, "maxResults": "1000",
                 "fields": "items(name,size,md5Hash),nextPageToken"}
            if start:
                q["startOffset"] = start
            if token:
                q["pageToken"] = token
            url = f"{subnet.GCS}/storage/v1/b/{self.bucket}/o?{urllib.parse.urlencode(q)}"
            page = json.loads(subnet.http_get(url, MAX_LISTING_BYTES, self.timeout,
                                              self.opener).decode("utf-8"))
            if not isinstance(page, dict):
                raise ValueError("the listing is not a JSON object")
            for item in page.get("items") or []:
                m = pat.fullmatch(str(item.get("name", ""))) if isinstance(item, dict) else None
                if not m:
                    continue
                try:
                    size = int(item.get("size", -1))
                    md5 = item.get("md5Hash")
                    md5 = base64.b64decode(str(md5), validate=True).hex() if md5 else None
                except (TypeError, ValueError):
                    continue
                out[menu_v4.epoch_index(m.group(1))] = (m.group(1), size, md5)
            token = str(page.get("nextPageToken") or "")
            if not token:
                return [(i, *out[i]) for i in sorted(out)]
        raise ValueError(f"the listing did not end within {MAX_LISTING_PAGES} pages")


def fetch_reveal(store, listed, limit, incoming=None):
    """(path of the bytes saved under `incoming`, or None when not given; reveal dict) for one
    listed reveal, checked against the listing's size and MD5; Stop(UNREACHABLE) when it is
    not that reveal."""
    _, eid, size, md5 = listed
    if size > limit:
        raise Stop(UNREACHABLE, f"reveal {eid} is listed at {size} bytes, more than {limit}")
    name = f"{store.netuid}/{eid}/reveal.json"
    data = store.get(name, limit)
    if len(data) != size or (md5 and hashlib.md5(data).hexdigest() != md5):
        raise Stop(UNREACHABLE, f"reveal {eid}: the bytes served are not the ones listed "
                                f"({len(data)} of {size} bytes, or another MD5)")
    try:
        reveal = json.loads(data.decode("utf-8"))
    except ValueError as e:
        raise Stop(UNREACHABLE, f"reveal {eid} is not JSON: {type(e).__name__}") from None
    if not isinstance(reveal, dict) or reveal.get("epoch_id") != eid:
        raise Stop(UNREACHABLE, f"reveal {eid} does not say it is {eid}")
    if incoming is None:
        return None, reveal
    path = os.path.join(incoming, f"{eid}.reveal.json")
    menu_v4.write_atomic(path, data)
    return path, reveal


def protocol_of(reveal):
    try:
        return int(reveal.get("protocol_version") or 1)
    except (TypeError, ValueError):
        return None


def champion_of(reveal):
    """The seat holder's head hash, or None (no seat yet, or not a hash). A v5 reveal names it
    in `seat_v5` (it publishes no `champion` block)."""
    if protocol_of(reveal) == 5:
        return reveal_v5.holder_of(reveal)
    c = reveal.get("champion")
    h = c.get("champion") if isinstance(c, dict) else None
    return h if isinstance(h, str) and _HEX64.fullmatch(h) else None


# ---- files in the heads directory -------------------------------------------------------
def read_json(path, limit=1 << 20):
    try:
        with open(path, "rb") as f:
            return json.loads(f.read(limit).decode("utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}


def write_json(path, doc, one_line=False):
    text = json.dumps(doc, sort_keys=True, separators=(",", ":") if one_line else None,
                      indent=None if one_line else 1)
    menu_v4.write_atomic(path, (text + "\n").encode("utf-8"))


def current_served(pointer):
    """(pointer dict or None, its raw doc): what is served now. A pointer that exists and
    cannot be read, or names bytes that are not its hash, is Stop(USAGE): an operator wrote
    something this script did not, or the heads directory was damaged."""
    if not os.path.exists(pointer):
        return None, None
    try:
        p = subnet.read_pointer(pointer)
    except subnet.ParityError as e:
        raise Stop(USAGE, str(e)) from None
    if not os.path.exists(p["head_path"]) or success.file_hash(p["head_path"]) != p["head_sha256"]:
        raise Stop(USAGE, f"head pointer {pointer} names {p['head_sha256'][:16]}, and "
                          f"{p['head_path']} is missing or holds other bytes")
    raw = {k: v for k, v in p.items() if k not in ("head_path", "menu_path")}
    return p, raw


def holder_v5(reveal):
    """The head a v5 reveal's exam spec publishes the holder's picks for, or None."""
    try:
        got = reveal_v5.holder_picks(reveal)
    except subnet.ParityError:
        return None
    return got[0] if got else None


def menu_source(reveal, protocol):
    """What MenuStore.for_reveal rebuilds the routing menu from: a v4 reveal itself; for v5
    the menu the exam's picks were made on: the reveal's own `menu` field (reveal_v5.holder_picks)."""
    if protocol == 5:
        got = reveal_v5.holder_picks(reveal)
        if got is not None:
            return got[3]
    return reveal


def pointer_doc(record, heads_dir, pointer):
    doc = {"version": subnet.POINTER_VERSION, "head_sha256": record["head_sha256"],
           "head": record["head_sha256"] + ".npz", "protocol": record["protocol"],
           "epoch": record["epoch"], "uid": record["uid"], "switched_at": now()}
    if record["protocol"] in menu_v4.MENU_PROTOCOLS:
        doc["menu_hash"] = record["menu_hash"]
        doc["menu"] = f"menus/{record['menu_hash']}.json"
    if os.path.abspath(os.path.dirname(os.path.abspath(pointer))) != os.path.abspath(heads_dir):
        doc["dir"] = os.path.abspath(heads_dir)
    return doc


@contextlib.contextmanager
def run_lock(heads_dir):
    """An exclusive, non-blocking flock: a second run while one holds it is Stop(OK). The
    kernel drops it when the process dies, so a killed run never leaves the lock held."""
    fd = os.open(os.path.join(heads_dir, LOCK_NAME), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop(OK, "BUSY: another follow_champion run holds the lock; it does the work") from None
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def time_budget(seconds):
    """SIGALRM after `seconds` (main thread only; 0 disables): the run stops with nothing
    switched, because the pointer is the last thing written."""
    if not seconds or threading.current_thread() is not threading.main_thread():
        yield
        return

    def fire(*_):
        raise Budget()
    old = signal.signal(signal.SIGALRM, fire)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# ---- one run ------------------------------------------------------------------------------
class Run:
    def __init__(self, args, embed=None, opener=None):
        self.a, self.embed = args, embed
        self.store = Store(args.bucket, args.netuid, args.timeout, opener)
        self.opener = opener
        self.heads = os.path.abspath(args.heads_dir)
        self.pointer = os.path.abspath(args.pointer or os.path.join(self.heads, "current.json"))
        self.state_path = os.path.join(self.heads, STATE_NAME)
        self.incoming = None        # a temporary directory for this run's downloads
        self.rows = []              # the listed reveals, newest first
        self.champion = self.served = None
        self.lagging = None         # the LAGGING line, when the lag passed the alert threshold

    def say(self, text):
        print(f"follow_champion: {text}", flush=True)

    def reveal(self, listed, keep=False):
        """A listed reveal; with `keep`, also saved for land_head to read."""
        return fetch_reveal(self.store, listed, self.a.max_reveal_bytes,
                            self.incoming if keep else None)

    def listed(self, state):
        hint = (state.get("seen") or {}).get("epoch")
        hint = hint if isinstance(hint, str) else None
        start = None
        if hint:
            try:
                start = f"{self.a.netuid}/e{max(0, menu_v4.epoch_index(hint) - self.a.lookback):08d}"
            except menu_v4.MenuError:
                start = None
        rows = self.store.list_reveals(start)
        if not rows and start:
            rows = self.store.list_reveals(None)      # the hint is ahead of the bucket
        if not rows:
            raise Stop(UNREACHABLE, f"no reveal under gs://{self.a.bucket}/{self.a.netuid}/")
        return rows[::-1][:self.a.lookback + 1]

    def scoring(self, rows, champion, protocol):
        """(path, reveal) of up to --parity-reveals reveals of this protocol that scored the
        champion's hash (protocol 4: that publish its picks as the seat holder's), newest
        first, within --lookback. Only those are kept: a reveal that did not score it is
        dropped as soon as it is read."""
        out = []
        for listed in rows:
            path, reveal = self.reveal(listed, keep=True)
            if protocol == 4:
                scored = subnet.holder_of(reveal) == champion
            elif protocol == 5:
                scored = holder_v5(reveal) == champion
            else:
                scored = subnet.uids_for_hash(reveal, champion)
            if protocol_of(reveal) == protocol and scored:
                out.append((path, reveal))
                if len(out) >= self.a.parity_reveals:
                    break
            else:
                os.remove(path)
            del reveal
        return out

    def embedder(self):
        """The serving embedding path, checked before any head is judged: a missing backbone
        is a deployment error (exit 2), never a refusal of the champion's head."""
        e = subnet.Embedder(self.a.model, self.a.cache or None)
        if not os.path.isdir(e.model_dir):
            raise Stop(USAGE, f"backbone not found: {e.model_dir} (python scripts/fetch_backbone.py, "
                              f"or --model / FUGAL_MODEL); nothing switched")
        return e

    def sweep(self):
        """Remove what a killed run left: download directories and unfinished atomic writes.
        Called under the lock, so no other run is writing them."""
        for d in (self.heads, os.path.join(self.heads, "menus")):
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for n in names:
                if n.startswith(".incoming."):
                    shutil.rmtree(os.path.join(d, n), ignore_errors=True)
                elif n.startswith(".tmp."):
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(d, n))

    def menus(self, cache):
        return menu_v4.MenuStore(cache, bucket=self.a.bucket, netuid=self.a.netuid,
                                 opener=self.opener, timeout=self.a.timeout)

    def menu_of(self, reveal, menus):
        """The menu a v4 reveal ran on (v5: its exam was picked on): rebuilt from the published
        source its `menu` field names (menu_v4.MenuStore.for_reveal; most epochs run on a
        carried menu)."""
        return menus.for_reveal(menu_source(reveal, protocol_of(reveal)))

    def same_route_v4(self, cur, scored, menus):
        """True when the served v4 pointer's menu routes and calls as the menu of the newest
        reveal that scored the head: the same full entries, requests, prices and pick means
        (a carried menu, or one where only provisional entries joined or left)."""
        newest = scored[0][1]
        if cur.get("menu_hash") == menu_v4.reveal_menu(menu_source(newest, protocol_of(newest))).hash:
            return True
        try:
            with open(cur["menu_path"], "rb") as f:
                mine = menu_v4.parse(f.read(menu_v4.MAX_MENU_BYTES + 1), cur["menu_hash"])
        except (OSError, menu_v4.MenuError):
            return False
        return self.menu_of(scored[0][1], menus).view_digest() == mine.view_digest()

    def run(self):
        state = read_json(self.state_path) or {}
        try:
            self._run(state)
        except Stop as s:
            self.track_lag(state, s)
            raise

    def track_lag(self, state, stop):
        """Record how long the served head has lagged the seat, and past --lag-alert-hours
        prepare one LAGGING line (main prints it and exits LAGGING). The clock starts at the
        first run that finds the holder's head published and does not serve it (refused,
        held, waiting for parity's inputs); it stops when the holder is served or switched
        to, or when there is nothing servable (no holder, its head not published yet)."""
        if stop.lag is None:
            return
        if stop.lag == "lag" and self.champion is not None and self.champion == self.served:
            stop = Stop(stop.code, stop.text, lag="clear")     # the holder IS served
        lag = state.get("lag") if isinstance(state.get("lag"), dict) else None
        if stop.lag == "clear":
            if lag is not None and not self.a.dry_run:
                state.pop("lag", None)
                write_json(self.state_path, state)
            return
        if lag is None or lag.get("served") != self.served or not isinstance(lag.get("since"), str):
            lag = {"since": now(), "served": self.served}
        lag["holder"] = self.champion
        if not self.a.dry_run:
            state["lag"] = lag
            write_json(self.state_path, state)
        try:
            hours = (dt.datetime.now(dt.timezone.utc)
                     - dt.datetime.fromisoformat(lag["since"])).total_seconds() / 3600
        except ValueError:
            return
        alert = self.a.lag_alert_hours
        if alert and hours >= alert:
            self.lagging = (f"LAGGING: serving {short(self.served)} while the seat holder is "
                            f"{str(self.champion)[:16]}, for {hours:.1f} h since {lag['since']} "
                            f"(alert at {alert:g} h)")

    def _run(self, state):
        a = self.a
        cur, cur_doc = current_served(self.pointer)
        served = cur["head_sha256"] if cur else None
        self.served = served

        rows = self.rows = self.listed(state)
        top = rows[0]
        seen = state.get("seen") or {}
        if [seen.get("epoch"), seen.get("size"), seen.get("md5")] != [top[1], top[2], top[3]]:
            # A reveal not read before: read it once, and remember what it says.
            _, newest = self.reveal(top)
            seen = {"epoch": top[1], "size": top[2], "md5": top[3],
                    "champion": champion_of(newest), "protocol": protocol_of(newest)}
            del newest
            state["seen"] = seen
            if not a.dry_run:
                write_json(self.state_path, state)
        eid, protocol, champion = seen["epoch"], seen["protocol"], seen["champion"]
        if champion is None and cur is None:
            # A fresh start (nothing landed here yet, e.g. a new sealed TD): the newest
            # reveal within --lookback that names a seat holder. Its head is landed exactly
            # like any other switch, with the same parity checks; nothing unverified is served.
            for listed in rows[1:]:
                _, older = self.reveal(listed)
                found, found_protocol = champion_of(older), protocol_of(older)
                del older
                if found is not None:
                    self.say(f"FIRST HEAD: {eid} names no seat holder; the newest reveal "
                             f"that does is {listed[1]} (champion {found[:16]}, "
                             f"v{found_protocol})")
                    eid, protocol, champion = listed[1], found_protocol, found
                    break
        self.champion = champion
        here = [served, cur.get("menu_hash") if cur else None]
        if champion is not None and champion == served and seen.get("unchanged_for") == here:
            raise Stop(OK, f"UNCHANGED: champion {champion[:16]} ({eid}, v{protocol}) is served",
                       lag="clear")
        if champion is None:
            raise Stop(OK, f"NO CHAMPION: {eid} names no seat holder; serving "
                           f"{short(served)} unchanged", lag="clear")
        if protocol not in (*subnet.PROTOCOLS, *menu_v4.MENU_PROTOCOLS):
            # Not an ordinary refusal: this fugal-core needs an update. Fails the unit.
            raise Stop(REFUSED, f"REFUSED: {eid} is protocol v{protocol}, which this fugal-core "
                                f"does not serve; serving {short(served)}", lag="lag")
        menu_cache = os.path.join(self.heads, "menus") if not a.dry_run else os.path.join(self.incoming, "menus")
        menus = self.menus(menu_cache)

        scored = None
        if champion == served:
            same = protocol not in menu_v4.MENU_PROTOCOLS
            if not same:
                # v4/v5: the same head is re-landed when the menu it would route on changed.
                scored = self.scoring(rows, champion, protocol)
                try:
                    # No recent reveal scored it: nothing to re-land on, keep serving.
                    same = not scored or (cur.get("protocol") == protocol
                                          and self.same_route_v4(cur, scored, menus))
                except menu_v4.MenuError as e:
                    raise Stop(UNREACHABLE, f"the menu of {scored[0][1].get('epoch_id')}: {e}") from None
            if same:
                if not a.dry_run:
                    state["seen"]["unchanged_for"] = here
                    write_json(self.state_path, state)
                menu = f" on menu {cur['menu_hash'][:16]}" if protocol in menu_v4.MENU_PROTOCOLS else ""
                raise Stop(OK, f"UNCHANGED: champion {champion[:16]} ({eid}, v{protocol}) is served{menu}",
                           lag="clear")

        refused = state.get("refused") or {}
        if refused.get("head") == champion and refused.get("epoch") == eid and not a.retry_refused:
            raise Stop(NOT_SWITCHING, f"REFUSED (already, at {eid}): {refused.get('reason')}; serving "
                                      f"{short(served)}", lag="lag")

        # The head, by hash. Not published yet is not a failure.
        try:
            data = self.store.get(f"heads/{a.netuid}/{champion}.npz", a.max_head_bytes)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise Stop(OK, f"WAITING: champion {champion[:16]} ({eid}) is not published yet; "
                               f"serving {short(served)}", lag="clear") from None
            raise
        except ValueError as e:
            raise Stop(NOT_SWITCHING, f"REFUSED: the head object for {champion[:16]}: {e}",
                       lag="lag") from None
        got = hashlib.sha256(data).hexdigest()
        if got != champion:
            raise Stop(NOT_SWITCHING, f"REFUSED: the store served {len(data)} bytes hashing to "
                                      f"{got[:16]}, not the champion {champion[:16]} (truncated or "
                                      f"other bytes)", lag="lag")
        candidate = os.path.join(self.incoming, champion + ".npz")
        menu_v4.write_atomic(candidate, data)

        if scored is None:
            scored = self.scoring(rows, champion, protocol)
        if not scored:
            raise Stop(NOT_SWITCHING, f"REFUSED: no v{protocol} reveal of the last {len(rows)} "
                                      f"scored {champion[:16]}; parity cannot be shown", lag="lag")

        if protocol == 5 and a.gate == "on" and served is not None:
            self.gate_v5(scored, champion, served)
        if protocol in menu_v4.MENU_PROTOCOLS:
            # Every menu parity needs, fetched (and checked) before anything is judged: a menu
            # the store does not serve yet is a retry, not a refusal of the head.
            for _, r in scored:
                try:
                    self.menu_of(r, menus)
                except menu_v4.MenuError as e:
                    raise Stop(UNREACHABLE, f"UNREACHABLE: the menu of {r.get('epoch_id')}: {e}; "
                                            f"serving {short(served)}") from None
        embed = self.embed or self.embedder()

        argv = [candidate, "--sha256", champion, "--protocol", str(protocol),
                "--netuid", str(a.netuid), "--out-dir", self.heads if not a.dry_run else self.incoming,
                "--cache", a.cache, "--bucket", a.bucket, "--menu-cache", menu_cache]
        for path, _ in scored:
            argv += ["--reveal", path]
        if a.model:
            argv += ["--model", a.model]
        if a.pool:
            argv += ["--pool", a.pool]
        largs = land_head.build_parser().parse_args(argv)
        self.say(f"landing champion {champion[:16]} ({eid}, v{protocol}) against "
                 f"{', '.join(r.get('epoch_id') for _, r in scored)}")
        try:
            record = land_head.land(largs, embed, menus)
        except land_head.Waiting as e:
            # An input parity needs is not published yet: not a refusal, not remembered.
            raise Stop(OK, f"WAITING: {e}; serving {short(served)}", lag="lag") from None
        except subnet.LocalInputError as e:
            # This host is broken, not the head: fail the unit loudly, remember nothing, and
            # leave the lag clock alone (it is not the seat's doing).
            raise Stop(USAGE, f"LOCAL ERROR: {e}; nothing switched, serving {short(served)}") from None
        except land_head.Refused as e:
            if not a.dry_run:
                state["refused"] = {"head": champion, "epoch": eid, "reason": str(e), "at": now()}
                write_json(self.state_path, state)
            raise Stop(NOT_SWITCHING, f"REFUSED: {e}; serving {short(served)}", lag="lag") from None
        if a.dry_run:
            raise Stop(OK, f"DRY RUN: would switch {short(served)} -> "
                           f"{champion[:16]} ({eid}, v{protocol}); nothing written", lag="lag")

        land_head.write(largs, record, menus)
        previous = dict(cur_doc) if cur_doc else None
        write_json(os.path.join(self.heads, ROLLBACK_NAME),
                   {**(previous or {"version": subnet.POINTER_VERSION, "head": None}),
                    "rollback_of": champion, "recorded_at": now()}, one_line=True)
        new = pointer_doc(record, self.heads, self.pointer)
        with open(os.path.join(self.heads, HISTORY_NAME), "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": new["switched_at"], "from": served, "to": champion,
                                "epoch": eid, "protocol": protocol,
                                "menu_hash": new.get("menu_hash")}, sort_keys=True) + "\n")
        write_json(self.pointer, new)
        state.pop("refused", None)
        write_json(self.state_path, state)
        menu = f" on menu {record['menu_hash'][:16]}" if protocol in menu_v4.MENU_PROTOCOLS else ""
        self.say(f"SWITCHED: {short(served)} -> {champion[:16]} "
                 f"({eid}, v{protocol}, uid {record['uid']}){menu}; pointer {self.pointer}")
        self.say(f"previous head kept; rollback record {os.path.join(self.heads, ROLLBACK_NAME)}")
        self.served = champion
        raise Stop(OK, f"RESTART: {a.restart_command}", lag="clear")

    def gate_v5(self, scored, champion, served):
        """Hold the switch when the newest seat evidence comparing the two heads shows the
        champion worse than the head served now (reveal_v5.verdict). No comparison published
        (e.g. the served head was never in the race): the subnet's own rule, which seats a
        head only by a margin over the holder it replaces, decides."""
        for _, reveal in scored:
            got = reveal_v5.verdict(reveal, champion, served)
            if got is None:
                continue
            kind, points = got
            at = "" if points is None else f" ({points:+.2f} S-points bound)"
            if kind == "worse":
                raise Stop(OK, f"HELD: {reveal.get('epoch_id')} shows champion {champion[:16]} worse "
                               f"than the served {served[:16]}{at}; serving {short(served)} "
                               f"(--gate off to switch anyway)", lag="clear")
            self.say(f"gate: champion {champion[:16]} beat the served {served[:16]}{at} "
                     f"({reveal.get('epoch_id')})")
            return
        self.say(f"gate: no published comparison of {champion[:16]} with the served "
                 f"{served[:16]}; the subnet's seat rule decides")

    def rollback(self):
        rec = read_json(os.path.join(self.heads, ROLLBACK_NAME))
        if not rec or "rollback_of" not in rec:
            raise Stop(USAGE, f"no rollback record in {self.heads}")
        cur, _ = current_served(self.pointer)
        if cur is None or cur["head_sha256"] != rec["rollback_of"]:
            raise Stop(USAGE, f"the rollback record undoes {str(rec['rollback_of'])[:16]}, which "
                              f"is not what {self.pointer} serves; edit the pointer by hand")
        prev = {k: v for k, v in rec.items() if k not in ("rollback_of", "recorded_at")}
        hold = f"rolled back from {rec['rollback_of']} at {now()}; delete this file to follow again\n"
        menu_v4.write_atomic(os.path.join(self.heads, HOLD_NAME), hold.encode())
        if prev.get("head") is None:
            os.remove(self.pointer)
            target = "the configured head (pointer removed)"
        else:
            tmp = self.pointer + ".check"
            write_json(tmp, prev)
            try:
                p = subnet.read_pointer(tmp)
            except subnet.ParityError as e:
                raise Stop(USAGE, f"the rollback record is not a pointer: {e}") from None
            finally:
                os.remove(tmp)
            if success.file_hash(p["head_path"]) != p["head_sha256"]:
                raise Stop(USAGE, f"{p['head_path']} no longer holds {p['head_sha256'][:16]}")
            write_json(self.pointer, prev)
            target = prev["head_sha256"][:16]
        with open(os.path.join(self.heads, HISTORY_NAME), "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": now(), "from": rec["rollback_of"], "to": prev.get("head_sha256"),
                                "rollback": True}, sort_keys=True) + "\n")
        self.say(f"ROLLED BACK: {rec['rollback_of'][:16]} -> {target}; following is on hold "
                 f"({os.path.join(self.heads, HOLD_NAME)})")
        raise Stop(OK, f"RESTART: {self.a.restart_command}")


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/follow_champion.py",
                                 description=__doc__.split("\n")[1])
    ap.add_argument("--bucket", default=env("FUGAL_REVEAL_BUCKET", "fugal-reveals"),
                    help="public reveal bucket (FUGAL_REVEAL_BUCKET; default fugal-reveals)")
    ap.add_argument("--netuid", type=int, default=int(env("FUGAL_NETUID", "70")),
                    help="subnet netuid (FUGAL_NETUID; default 70)")
    ap.add_argument("--heads-dir", default=env("FUGAL_HEADS_DIR", os.path.join(REPO, "artifacts", "heads")),
                    help="where landed heads, records, menus and the run's state live (FUGAL_HEADS_DIR)")
    ap.add_argument("--pointer", default=env("FUGAL_HEAD_POINTER"),
                    help="the pointer the server reads (FUGAL_HEAD_POINTER; default "
                         "<heads-dir>/current.json)")
    ap.add_argument("--model", default=env("FUGAL_MODEL"),
                    help="pinned backbone dir (FUGAL_MODEL; default artifacts/Qwen3-0.6B)")
    ap.add_argument("--cache", default=subnet.default_parity_cache(REPO),
                    help="embedding cache dir ('' disables; FUGAL_PARITY_CACHE)")
    ap.add_argument("--parity-reveals", type=int, default=3,
                    help="reveals that scored the head to prove parity on (default 3)")
    ap.add_argument("--lookback", type=int, default=48,
                    help="older reveals searched for ones that scored it (default 48)")
    ap.add_argument("--max-head-bytes", type=int, default=success.MAX_BYTES)
    ap.add_argument("--max-reveal-bytes", type=int, default=MAX_REVEAL_BYTES)
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds per request")
    ap.add_argument("--budget", type=int, default=int(env("FUGAL_FOLLOW_BUDGET", "1200")),
                    help="seconds the whole run may take, then it stops with nothing switched "
                         "(0: no limit)")
    ap.add_argument("--restart-command",
                    default=env("FUGAL_RESTART_COMMAND", "systemctl restart fugal.service"),
                    help="printed after a switch, never run (FUGAL_RESTART_COMMAND)")
    ap.add_argument("--pool", default=env("FUGAL_V5_POOL"),
                    help="protocol 5: the v5 pool file whose route texts parity embeds (FUGAL_V5_POOL)")
    ap.add_argument("--gate", choices=("on", "off"), default=env("FUGAL_FOLLOW_GATE", "on"),
                    help="protocol 5: hold a switch to a champion a published comparison shows "
                         "worse than the served head (FUGAL_FOLLOW_GATE; default on)")
    ap.add_argument("--lag-alert-hours", type=float,
                    default=float(env("FUGAL_FOLLOW_LAG_ALERT_HOURS", "3")),
                    help="print one LAGGING line and exit 5 once the served head has lagged a "
                         "published seat holder this long (FUGAL_FOLLOW_LAG_ALERT_HOURS; default "
                         "3; 0 never)")
    ap.add_argument("--retry-refused", action="store_true",
                    help="check again a champion already refused at the newest reveal")
    ap.add_argument("--dry-run", action="store_true",
                    help="run every check, write nothing, say what would happen")
    ap.add_argument("--rollback", action="store_true",
                    help="serve the head the rollback record names again, and put following "
                         "on hold (delete <heads-dir>/HOLD to resume)")
    return ap


def main(argv=None, embed=None, opener=None):
    args = build_parser().parse_args(argv)
    if args.parity_reveals < 1 or args.lookback < 0 or args.max_head_bytes < 1 or args.max_reveal_bytes < 1:
        print("follow_champion: --parity-reveals, --max-*-bytes must be positive", file=sys.stderr)
        return USAGE
    run = Run(args, embed, opener)
    code = OK
    try:
        with time_budget(args.budget):
            if not args.dry_run:
                os.makedirs(run.heads, exist_ok=True)
            # A dry run writes nothing, not even the lock file.
            lock = contextlib.nullcontext() if args.dry_run else run_lock(run.heads)
            with lock:
                if not args.rollback and os.path.exists(os.path.join(run.heads, HOLD_NAME)):
                    raise Stop(OK, f"HOLD: following is paused ({os.path.join(run.heads, HOLD_NAME)})")
                if not args.dry_run:
                    run.sweep()
                parent = run.heads if not args.dry_run else None
                run.incoming = tempfile.mkdtemp(prefix=".incoming.", dir=parent)
                try:
                    if args.rollback:
                        run.rollback()
                    run.run()
                finally:
                    shutil.rmtree(run.incoming, ignore_errors=True)
    except Stop as s:
        code = s.code
        run.say(s.text)
        if run.lagging:
            run.say(run.lagging)
            if code in (OK, NOT_SWITCHING):
                code = LAGGING
    except Budget:
        code = UNREACHABLE
        run.say(f"STOPPED: the time budget ({args.budget}s) was spent; nothing switched")
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException,
            ValueError) as e:
        # Network failures, timeouts, HTTP errors other than a missing head, a listing that
        # is not JSON or too large: the store could not be read this time.
        code = UNREACHABLE
        run.say(f"UNREACHABLE: {type(e).__name__}: {str(e)[:200]}; nothing switched")
    except OSError as e:
        code = USAGE
        run.say(f"LOCAL ERROR: {type(e).__name__}: {str(e)[:200]}; nothing switched")
    return code


if __name__ == "__main__":
    use_utf8()
    sys.exit(main())
