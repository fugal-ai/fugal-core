"""scripts/follow_champion.py: follow the subnet's champion, or keep serving and say why.

A fake public bucket (tests/fake_store.py) holds the reveals, heads and menus; no socket is
opened. Embeddings are the fixtures' own (no backbone). v3 heads and reveals are the synthetic
ones tests/test_subnet_head.py lands; v4 ones are built from tests/fixtures/v4, whose first
reveal carries the picks the subnet's own picks_and_odds_v4 made.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np


REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts", REPO / "verify", Path(__file__).parent):
    sys.path.insert(0, str(p))

import follow_champion as F  # noqa: E402
import test_subnet_head as T  # noqa: E402
import test_v4_landing as L  # noqa: E402
import test_v4_serving as S  # noqa: E402
import v4_reveals as R  # noqa: E402
from fake_store import FakeStore  # noqa: E402

from fugal import menu_v4, router, subnet  # noqa: E402

N = 24                       # questions per synthetic v3 reveal


def epoch(i):
    return f"e{i:08d}"


def v3_head(seed):
    """(bytes, sha256, loaded arrays) of a synthetic protocol v3 head."""
    data = T.npz_bytes(T.make_subnet_head(3, seed=seed))
    return data, hashlib.sha256(data).hexdigest(), subnet.load_head_bytes(data)


def v3_reveal(z, h, eid, champion=None, others=()):
    """A v3 reveal at `eid` that scored head `h` (uid 12); every v3 reveal here asks the same
    questions with the same embeddings, so one embed serves them all."""
    reveal, embed = T.make_reveal_v3(z, h, n=N, epoch=eid)
    for i, other in enumerate(others):
        reveal["head_hashes"][str(40 + i)] = other
    reveal["champion"] = {"event": "hold", "champion": champion or h}
    return reveal, embed


def v4_reveal(rows, W, b, menu, H, eid=None, back=2, **kw):
    """(reveal, source bytes): a final-format v4 reveal of head (rows, W, b) on `menu`
    (carried to `eid`), whose published holder picks are the ones menu_v4.picks_and_odds
    makes (proved equal to the subnet's in tests/test_v4_menu.py)."""
    if eid and eid != menu.epoch_id:
        menu = menu_v4.parse(menu_v4.carried(menu.raw, menu_v4.epoch_index(eid)))
    _, picks = menu_v4.picks_and_odds(W, b, rows, menu, H)
    h = hashlib.sha256(L.V.B.head_npz(rows, W, b)).hexdigest()
    return R.build(menu, h, R.holder_doc(h, picks, menu.ids()), len(H), back=back, **kw)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.heads = self.d / "heads"
        self.store = FakeStore()
        self.embed = None

    def tearDown(self):
        self.tmp.cleanup()

    def put_reveal(self, reveal):
        self.store.put(f"70/{reveal['epoch_id']}/reveal.json", json.dumps(reveal).encode())

    def put_head(self, data):
        self.store.put(f"heads/70/{hashlib.sha256(data).hexdigest()}.npz", data)

    def head_url(self, h):
        return self.store.url(f"heads/70/{h}.npz")

    def run_main(self, *extra, embed=None):
        argv = ["--heads-dir", str(self.heads), "--cache", "", "--budget", "0", *extra]
        with T.clean_env(), contextlib.redirect_stdout(io.StringIO()) as out:
            code = F.main(argv, embed=embed or (lambda ps: self.embed(ps)), opener=self.store.opener)
        return code, out.getvalue()

    def pointer(self):
        p = self.heads / "current.json"
        return json.loads(p.read_text()) if p.exists() else None

    def leftovers(self):
        """Temporary files or download directories left in the heads directory."""
        return [n for n in os.listdir(self.heads) if n.startswith((".incoming.", ".tmp."))] \
            if self.heads.exists() else []

    def land_v3(self, seed, eid):
        data, h, z = v3_head(seed)
        reveal, self.embed = v3_reveal(z, h, eid)
        self.put_reveal(reveal)
        self.put_head(data)
        return data, h, z


class FollowV3(Base):
    def test_a_new_champion_is_landed_and_the_pointer_switched(self):
        data, h, _ = self.land_v3(1, epoch(1000))
        code, out = self.run_main("--restart-command", "systemctl restart my-fugal")
        self.assertEqual(code, 0, out)
        self.assertIn("SWITCHED", out)
        self.assertTrue(out.rstrip().endswith("RESTART: systemctl restart my-fugal"), out)
        p = self.pointer()
        self.assertEqual((p["head_sha256"], p["head"], p["protocol"], p["epoch"]),
                         (h, f"{h}.npz", 3, epoch(1000)))
        self.assertNotIn("dir", p)                        # beside the heads: paths are relative
        self.assertEqual((self.heads / f"{h}.npz").read_bytes(), data)
        rec = json.loads((self.heads / f"{h}.landed.json").read_text())
        self.assertEqual((rec["head_sha256"], rec["protocol"], rec["parity"][0]["equal"]), (h, 3, N))
        rollback = (self.heads / "rollback.json").read_text()
        self.assertEqual(rollback.count("\n"), 1)         # one line
        self.assertEqual((json.loads(rollback)["head"], json.loads(rollback)["rollback_of"]), (None, h))
        self.assertEqual(len((self.heads / "switches.jsonl").read_text().splitlines()), 1)
        self.assertEqual(self.leftovers(), [])
        # The server serves exactly what the pointer names.
        with mock.patch.object(router, "HEAD_POINTER", str(self.heads / "current.json")):
            self.assertEqual(router.serving_paths(), (str(self.heads / f"{h}.npz"), None))

    def test_an_unchanged_champion_does_nothing(self):
        _, h, z = self.land_v3(1, epoch(1000))
        self.assertEqual(self.run_main()[0], 0)
        before = (self.heads / "current.json").read_bytes()
        self.store.requests.clear()
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("UNCHANGED", out)
        self.assertEqual((self.heads / "current.json").read_bytes(), before)
        # Only the listing is read: the reveal was read before and the head is not fetched.
        self.assertTrue(all("/storage/v1/b/" in u for u in self.store.requests), self.store.requests)
        # A new epoch with the same champion: its reveal is read once, nothing else.
        self.put_reveal(v3_reveal(z, h, epoch(1001))[0])
        self.store.requests.clear()
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("UNCHANGED", out)
        self.assertNotIn(self.head_url(h), self.store.requests)
        self.assertEqual((self.heads / "current.json").read_bytes(), before)

    def test_the_next_champion_replaces_it_and_the_previous_head_is_kept(self):
        _, a, _ = self.land_v3(1, epoch(1000))
        self.assertEqual(self.run_main()[0], 0)
        _, b, _ = self.land_v3(2, epoch(1001))
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.pointer()["head_sha256"], b)
        self.assertTrue((self.heads / f"{a}.npz").exists())
        self.assertTrue((self.heads / f"{a}.landed.json").exists())
        rollback = json.loads((self.heads / "rollback.json").read_text())
        self.assertEqual((rollback["head_sha256"], rollback["rollback_of"]), (a, b))
        self.assertEqual([json.loads(x)["to"] for x in (self.heads / "switches.jsonl").read_text().splitlines()],
                         [a, b])

    def test_parity_runs_on_several_reveals_that_scored_it(self):
        data, h, z = v3_head(1)
        self.put_head(data)
        for i in range(5):
            reveal, self.embed = v3_reveal(z, h, epoch(1000 + i))
            self.put_reveal(reveal)
        code, out = self.run_main("--parity-reveals", "3")
        self.assertEqual(code, 0, out)
        rec = json.loads((self.heads / f"{h}.landed.json").read_text())
        self.assertEqual([r["epoch"] for r in rec["parity"]], [epoch(1004), epoch(1003), epoch(1002)])

    def test_a_champion_that_did_not_serve_this_epoch_is_checked_on_older_reveals(self):
        data, h, z = v3_head(1)
        self.put_head(data)
        reveal, self.embed = v3_reveal(z, h, epoch(1000))
        self.put_reveal(reveal)
        _, other, z2 = v3_head(9)
        later, _ = v3_reveal(z2, other, epoch(1001), champion=h)      # the seat holder was away
        self.put_reveal(later)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.pointer()["head_sha256"], h)

    def test_not_published_yet_waits(self):
        data, h, z = v3_head(1)
        reveal, self.embed = v3_reveal(z, h, epoch(1000))
        self.put_reveal(reveal)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("WAITING", out)
        self.assertIsNone(self.pointer())
        self.assertFalse((self.heads / f"{h}.npz").exists())
        self.put_head(data)                                  # published later: the next run lands it
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(self.pointer()["head_sha256"], h)

    def test_no_champion_does_nothing(self):
        _, h, z = v3_head(1)
        reveal, self.embed = v3_reveal(z, h, epoch(1000))
        reveal["champion"] = {"event": "none", "champion": None}
        self.put_reveal(reveal)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("NO CHAMPION", out)

    def test_a_fresh_start_lands_the_newest_holder_within_the_lookback(self):
        # e1001 names no seat holder; nothing is landed here yet, so the follower goes back
        # to e1000's holder and lands it with the usual parity checks.
        data, h, z = self.land_v3(1, epoch(1000))
        _, h2, z2 = v3_head(2)
        empty, _ = v3_reveal(z2, h2, epoch(1001))
        empty["champion"] = {"event": "none", "champion": None}
        self.put_reveal(empty)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn(f"FIRST HEAD: {epoch(1001)} names no seat holder", out)
        self.assertIn("SWITCHED", out)
        p = self.pointer()
        self.assertEqual((p["head_sha256"], p["epoch"]), (h, epoch(1000)))
        # Next run: something is landed, so an empty seat changes nothing again.
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("NO CHAMPION", out)
        self.assertEqual(self.pointer()["head_sha256"], h)

    def test_a_fresh_start_with_no_holder_in_the_lookback_lands_nothing(self):
        _, h, z = v3_head(1)
        reveal, self.embed = v3_reveal(z, h, epoch(1000))
        reveal["champion"] = {"event": "none", "champion": None}
        self.put_reveal(reveal)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("NO CHAMPION", out)
        self.assertIsNone(self.pointer())


class Refusals(Base):
    def setUp(self):
        super().setUp()
        _, self.a, _ = self.land_v3(1, epoch(1000))
        self.assertEqual(self.run_main()[0], 0)
        self.served = (self.heads / "current.json").read_bytes()
        self.data, self.b, self.z = v3_head(2)
        self.reveal, self.embed = v3_reveal(self.z, self.b, epoch(1001))
        self.put_reveal(self.reveal)
        self.key = f"heads/70/{self.b}.npz"
        self.store.put(self.key, self.data)

    def assert_kept(self, code, out, why, exit_code=F.NOT_SWITCHING):
        self.assertEqual(code, exit_code, out)
        self.assertIn(why, out)
        self.assertEqual((self.heads / "current.json").read_bytes(), self.served)
        self.assertFalse((self.heads / f"{self.b}.npz").exists())
        self.assertEqual(self.leftovers(), [])

    def test_sha_mismatch(self):
        self.store.serve[self.key] = v3_head(3)[0]
        self.assert_kept(*self.run_main(), "not the champion")

    def test_truncated_download(self):
        self.store.serve[self.key] = self.data[: len(self.data) // 2]
        self.assert_kept(*self.run_main(), "truncated")

    def test_parity_failure_keeps_the_old_head(self):
        d = self.reveal["routing_decisions"]["12"]
        d[3] = (d[3] + 1) % len(self.reveal["models"])
        self.put_reveal(self.reveal)
        self.assert_kept(*self.run_main(), "parity FAILED")
        # Remembered for this epoch: the next run does not download or embed again.
        self.store.requests.clear()
        self.assert_kept(*self.run_main(embed=self.fail), "REFUSED (already")
        self.assertNotIn(self.store.url(self.key), self.store.requests)
        # ...unless asked to, or a new reveal is published.
        self.assert_kept(*self.run_main("--retry-refused"), "parity FAILED")

    def fail(self, ps):
        raise AssertionError("no embedding expected")

    def test_an_invalid_artifact(self):
        bad = b"PK\x03\x04 not a head"
        h = hashlib.sha256(bad).hexdigest()
        self.reveal["champion"]["champion"] = h
        self.reveal["head_hashes"]["12"] = h
        self.put_reveal(self.reveal)
        self.store.put(f"heads/70/{h}.npz", bad)
        code, out = self.run_main()
        self.assertEqual(code, F.NOT_SWITCHING, out)
        self.assertIn("artifact rejected", out)
        self.assertEqual((self.heads / "current.json").read_bytes(), self.served)

    def test_oversized_objects_are_refused(self):
        self.assert_kept(*self.run_main("--max-head-bytes", str(len(self.data) - 1)), "larger than")
        self.store.put(self.key, self.data + b"\0" * (1024 * 1024))   # over the 1 MiB cap
        self.assert_kept(*self.run_main(), "larger than")
        self.store.put(self.key, self.data)
        size = len(json.dumps(self.reveal))
        self.assert_kept(*self.run_main("--max-reveal-bytes", str(size - 1)), "more than", exit_code=3)

    def test_a_reveal_that_is_not_the_listed_one(self):
        self.store.serve[f"70/{epoch(1001)}/reveal.json"] = json.dumps(self.reveal).encode()[:-10]
        self.assert_kept(*self.run_main(), "not the ones listed", exit_code=3)

    def test_an_unreachable_or_lying_store(self):
        def down(req, timeout=None):
            raise urllib.error.URLError("no route to host")
        with T.clean_env(), contextlib.redirect_stdout(io.StringIO()) as out:
            code = F.main(["--heads-dir", str(self.heads), "--cache", "", "--budget", "0"],
                          embed=self.fail, opener=down)
        self.assertEqual(code, 3, out.getvalue())
        self.assertIn("UNREACHABLE", out.getvalue())
        self.store.fail[self.key] = urllib.error.HTTPError(self.store.url(self.key), 503, "busy", {}, None)
        self.assert_kept(*self.run_main(), "UNREACHABLE", exit_code=3)

    def test_two_concurrent_runs(self):
        inside, release = threading.Event(), threading.Event()

        def hold(url):
            if url == self.store.url(self.key) and not inside.is_set():
                inside.set()
                release.wait(10)
        self.store.on_get = hold
        first = {}
        t = threading.Thread(target=lambda: first.update(zip(("code", "out"), self.run_main(), strict=True)))
        t.start()
        self.assertTrue(inside.wait(10))
        code, out = self.run_main()                    # while the first holds the lock
        self.assertEqual(code, 0, out)
        self.assertIn("BUSY", out)
        self.assertEqual((self.heads / "current.json").read_bytes(), self.served)
        release.set()
        t.join(30)
        self.assertEqual(first["code"], 0, first.get("out"))
        self.assertEqual(self.pointer()["head_sha256"], self.b)

    def test_a_missing_backbone_is_a_deployment_error_not_a_refusal(self):
        argv = ["--heads-dir", str(self.heads), "--cache", "", "--budget", "0",
                "--model", str(self.d / "no-backbone")]
        with T.clean_env(), contextlib.redirect_stdout(io.StringIO()) as out:
            code = F.main(argv, embed=None, opener=self.store.opener)
        self.assertEqual(code, 2, out.getvalue())
        self.assertIn("backbone not found", out.getvalue())
        self.assertNotIn("refused", json.loads((self.heads / F.STATE_NAME).read_text()))
        self.assertEqual((self.heads / "current.json").read_bytes(), self.served)

    def test_the_time_budget_stops_the_run_with_nothing_switched(self):
        import time
        self.store.on_get = lambda url: time.sleep(5) if url == self.store.url(self.key) else None
        argv = ["--heads-dir", str(self.heads), "--cache", "", "--budget", "1"]
        with T.clean_env(), contextlib.redirect_stdout(io.StringIO()) as out:
            code = F.main(argv, embed=self.embed, opener=self.store.opener)
        self.assertEqual(code, 3, out.getvalue())
        self.assertIn("time budget", out.getvalue())
        self.assertEqual((self.heads / "current.json").read_bytes(), self.served)
        self.assertEqual(self.leftovers(), [])

    def test_what_a_killed_run_left_is_swept(self):
        (self.heads / ".incoming.dead").mkdir()
        (self.heads / ".incoming.dead" / "x.npz").write_bytes(b"partial")
        (self.heads / ".tmp.dead").write_bytes(b"partial")
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(self.leftovers(), [])
        self.assertEqual(self.pointer()["head_sha256"], self.b)

    def test_dry_run_checks_everything_and_writes_nothing(self):
        before = sorted(os.listdir(self.heads))
        state = (self.heads / F.STATE_NAME).read_bytes()
        code, out = self.run_main("--dry-run")
        self.assertEqual(code, 0, out)
        self.assertIn("DRY RUN: would switch", out)
        self.assertIn("parity: 1 pair(s)", out)
        self.assertEqual(sorted(os.listdir(self.heads)), before)
        self.assertEqual((self.heads / F.STATE_NAME).read_bytes(), state)
        self.assertEqual((self.heads / "current.json").read_bytes(), self.served)


class Rollback(Base):
    def test_rollback_serves_the_previous_head_and_holds(self):
        _, a, _ = self.land_v3(1, epoch(1000))
        self.assertEqual(self.run_main()[0], 0)
        _, b, _ = self.land_v3(2, epoch(1001))
        self.assertEqual(self.run_main()[0], 0)
        code, out = self.run_main("--rollback")
        self.assertEqual(code, 0, out)
        self.assertIn("RESTART:", out)
        self.assertEqual(self.pointer()["head_sha256"], a)
        self.assertTrue((self.heads / "HOLD").exists())
        code, out = self.run_main()                        # on hold: does not switch back to b
        self.assertEqual(code, 0, out)
        self.assertIn("HOLD", out)
        self.assertEqual(self.pointer()["head_sha256"], a)
        self.assertEqual(self.run_main("--rollback")[0], 2)   # the record undoes b, not a
        (self.heads / "HOLD").unlink()
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(self.pointer()["head_sha256"], b)

    def test_rolling_back_the_first_switch_removes_the_pointer(self):
        self.land_v3(1, epoch(1000))
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(self.run_main("--rollback")[0], 0)
        self.assertIsNone(self.pointer())
        with mock.patch.object(router, "HEAD_POINTER", str(self.heads / "current.json")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(router.serving_paths(), (router.HEAD, router.MENU))

    def test_a_pointer_elsewhere_names_the_heads_directory(self):
        self.land_v3(1, epoch(1000))
        elsewhere = self.d / "etc" / "pointer.json"
        self.assertEqual(self.run_main("--pointer", str(elsewhere))[0], 0)
        p = json.loads(elsewhere.read_text())
        self.assertEqual(p["dir"], str(self.heads))
        self.assertEqual(subnet.read_pointer(elsewhere)["head_path"], str(self.heads / p["head"]))

    def test_a_damaged_pointer_is_not_overwritten(self):
        self.land_v3(1, epoch(1000))
        self.heads.mkdir()
        (self.heads / "current.json").write_text("{not json")
        code, out = self.run_main()
        self.assertEqual(code, 2, out)
        self.assertEqual((self.heads / "current.json").read_text(), "{not json")


class FollowV4(Base):
    """Across the v3 -> v4 switch, and a v4 champion whose menu changes."""

    def setUp(self):
        super().setUp()
        c = L.case("seed", "extra")
        self.c = c
        # The subnet's own holder-pick document; the store holds the menu's source.
        self.reveal, self.embed4, self.menu, self.head, self.src = L.make_reveal_v4(c)
        self.h = hashlib.sha256(self.head).hexdigest()
        self.raw, self.rows, self.W, self.b, self.H, _ = L.V.B.case_inputs(L.V.MENUS, tuple(c["case"]))

    def put_menu(self, raw):
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(raw).hexdigest()), raw)

    def publish_v4(self):
        self.put_reveal(self.reveal)
        self.put_head(self.head)
        self.put_menu(self.src)

    def test_v3_to_v4(self):
        _, a, _ = self.land_v3(1, epoch(29000))
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(self.pointer()["protocol"], 3)
        self.publish_v4()                                  # e00030000: protocol 4 from here
        code, out = self.run_main(embed=self.embed4)
        self.assertEqual(code, 0, out)
        p = self.pointer()
        self.assertEqual((p["head_sha256"], p["protocol"], p["menu_hash"], p["menu"]),
                         (self.h, 4, self.menu.hash, f"menus/{self.menu.hash}.json"))
        self.assertEqual((self.heads / p["menu"]).read_bytes(), self.menu.raw)
        self.assertEqual(json.loads((self.heads / "rollback.json").read_text())["head_sha256"], a)
        # The server routes through the pointer exactly as the subnet picked.
        with S.serving("unused", pointer=self.heads / "current.json") as f:
            for q in (0, 7, 31, 90):
                S.StubBackbone.h = self.H[q]
                self.assertEqual(f.route("q")[0][0], self.c["picks"][q])
            self.assertEqual(f.identity["menu_hash"], self.menu.hash)

    def test_a_v4_head_whose_menu_is_not_published_is_not_switched_to(self):
        self.put_reveal(self.reveal)
        self.put_head(self.head)
        code, out = self.run_main(embed=self.fail)
        self.assertEqual(code, 3, out)                     # a retry, not a refusal of the head
        self.assertIn("unavailable", out)
        self.assertIsNone(self.pointer())
        self.put_menu(self.src)
        self.assertEqual(self.run_main(embed=self.embed4)[0], 0)
        self.assertEqual(self.pointer()["menu_hash"], self.menu.hash)

    def fail(self, ps):
        raise AssertionError("no embedding expected")

    def test_the_same_champion_follows_its_menu(self):
        self.publish_v4()
        self.assertEqual(self.run_main(embed=self.embed4)[0], 0)
        first = self.pointer()
        # A carried menu (same state, a later epoch): rebuilt from its source, routes
        # identically, so nothing changes.
        r, src = v4_reveal(self.rows, self.W, self.b, self.menu, self.H, epoch(30001))
        self.put_reveal(r)
        self.put_menu(src)
        code, out = self.run_main(embed=self.embed4)
        self.assertEqual(code, 0, out)
        self.assertIn("UNCHANGED", out)
        self.assertEqual(self.pointer(), first)
        # A repriced menu: the same head is landed again on it, with parity on it.
        repriced = menu_v4.parse(L.V.MENUS["repriced"])
        r, src = v4_reveal(self.rows, self.W, self.b, repriced, self.H, back=0)
        self.put_reveal(r)
        self.put_menu(src)
        code, out = self.run_main("--parity-reveals", "1", embed=self.embed4)
        self.assertEqual(code, 0, out)
        p = self.pointer()
        self.assertEqual((p["head_sha256"], p["menu_hash"]), (self.h, repriced.hash))
        self.assertEqual(json.loads((self.heads / "rollback.json").read_text())["menu_hash"], self.menu.hash)
        self.assertEqual(self.run_main(embed=self.embed4)[1].count("UNCHANGED"), 1)

    def test_v4_parity_failure_keeps_the_old_head(self):
        _, a, _ = self.land_v3(1, epoch(29000))
        self.assertEqual(self.run_main()[0], 0)
        L.flip_pick(self.reveal, 0)
        self.publish_v4()
        code, out = self.run_main(embed=self.embed4)
        self.assertEqual(code, F.NOT_SWITCHING, out)
        self.assertIn("parity FAILED", out)
        self.assertEqual(self.pointer()["head_sha256"], a)

    def test_a_v4_reveal_with_extra_rows_and_missing_rows_heads(self):
        for kind in ("extra", "missing"):
            with self.subTest(kind):
                self.store = FakeStore()
                self.heads = self.d / f"heads-{kind}"
                c = L.case("half_without_pick" if kind == "missing" else "seed", kind)
                reveal, embed, menu, head, src = L.make_reveal_v4(c)
                self.put_reveal(reveal)
                self.put_head(head)
                self.put_menu(src)
                code, out = self.run_main(embed=embed)
                self.assertEqual(code, 0, out)
                self.assertEqual(self.pointer()["menu_hash"], menu.hash)


class AtTheSwitch(Base):
    """The v3 -> v4 switch on reveals the subnet's own shipped loops wrote in its offline
    rehearsal (tests/fixtures/v4/rehearsal): the flip run (v4 from e00000012, the seat empty)
    and the seat-take run (empty at e00000020-21, filled at 22, held, taken at 25, held).

    Rules: before the first v4 champion the last v3 champion keeps being served; the first
    v4 champion is followed; a new holder replaces it; a holder on a carried menu that
    routes the same is left alone."""

    def setUp(self):
        super().setUp()
        self.embed4 = R.rehearsal_embedder()
        for name in ("heads", "menus"):
            for path in (R.REHEARSAL / name).iterdir():
                key = f"heads/70/{path.name}" if name == "heads" else f"70/menus/{path.name}"
                self.store.put(key, path.read_bytes())

    def publish(self, name, first, last=None):
        for eid, r in R.rehearsal(name):
            if first <= menu_v4.epoch_index(eid) <= (last if last is not None else first):
                self.put_reveal(r)

    def test_the_last_v3_champion_is_served_until_a_v4_champion_exists(self):
        _, a, _ = self.land_v3(1, epoch(10))
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(self.pointer()["head_sha256"], a)
        self.publish("flip", 11, 17)        # the rehearsal's last v3 epoch, then v4, seat empty
        for _ in range(2):
            code, out = self.run_main(embed=self.fail)
            self.assertEqual(code, 0, out)
            self.assertIn("NO CHAMPION: e00000017 names no seat holder", out)
            self.assertEqual(self.pointer()["head_sha256"], a)
            self.assertEqual(self.pointer()["protocol"], 3)
        self.publish("seat-take", 20, 21)   # still empty
        self.assertIn("NO CHAMPION: e00000021", self.run_main(embed=self.fail)[1])
        self.assertEqual(self.pointer()["head_sha256"], a)

    def fail(self, ps):
        raise AssertionError("no embedding expected")

    def test_the_first_v4_champion_is_followed_then_its_successor(self):
        _, a, _ = self.land_v3(1, epoch(10))
        self.assertEqual(self.run_main()[0], 0)
        self.publish("seat-take", 20, 22)   # the seat is filled at e00000022
        code, out = self.run_main(embed=self.embed4)
        self.assertEqual(code, 0, out)
        filled = R.rehearsal("seat-take")[2][1]
        holder = filled["champion"]["champion"]
        p = self.pointer()
        self.assertEqual((p["head_sha256"], p["protocol"], p["epoch"], p["menu_hash"]),
                         (holder, 4, "e00000022", filled["menu"]["hash"]))
        menu = menu_v4.parse((self.heads / p["menu"]).read_bytes(), p["menu_hash"])
        self.assertNotEqual(filled["menu"]["source"]["hash"], menu.hash)    # rebuilt, carried
        self.assertEqual(json.loads((self.heads / "rollback.json").read_text())["head_sha256"], a)
        rec = json.loads((self.heads / f"{holder}.landed.json").read_text())
        self.assertEqual([(r["epoch"], r["questions"], r["equal"]) for r in rec["parity"]],
                         [("e00000022", 200, 200)])
        # Held on carried menus: nothing to do.
        self.publish("seat-take", 23, 24)
        code, out = self.run_main(embed=self.fail)
        self.assertEqual(code, 0, out)
        self.assertIn("UNCHANGED", out)
        # Taken at e00000025 by another head: followed, with parity on its published picks.
        self.publish("seat-take", 25, 27)
        code, out = self.run_main(embed=self.embed4)
        self.assertEqual(code, 0, out)
        taker = R.rehearsal("seat-take")[5][1]["champion"]["champion"]
        self.assertNotEqual(taker, holder)
        self.assertEqual(self.pointer()["head_sha256"], taker)
        rec = json.loads((self.heads / f"{taker}.landed.json").read_text())
        self.assertEqual([r["epoch"] for r in rec["parity"]], ["e00000027", "e00000026", "e00000025"])
        self.assertTrue(all(r["equal"] == r["questions"] == 200 for r in rec["parity"]))
        self.assertEqual(json.loads((self.heads / "rollback.json").read_text())["head_sha256"], holder)
        self.assertIn("UNCHANGED", self.run_main(embed=self.fail)[1])


class MenuChanges(Base):
    """A served v4 champion while its menu changes, on the flip run's real menus: a
    proposal joins as a provisional entry at e00000014, is made full at e00000016 (with a
    refresh of prices and pick means), and lab-a/model-one@low is retired at e00000017.

    Rules: a provisional entry is never picked, so its joining changes nothing served (no
    re-landing); once it is full, or when an entry the champion routes to is retired or
    repriced, the champion is landed again on the newest menu, with parity there, so the
    served picks are the validators' picks on that menu (a retired entry is never picked
    again, a new full entry may be)."""

    def setUp(self):
        super().setUp()
        self.flip = dict(R.rehearsal("flip"))
        self.menus = R.rehearsal_menus(self.d)
        for path in (R.REHEARSAL / "menus").iterdir():
            self.store.put(f"70/menus/{path.name}", path.read_bytes())
        # A head with rows for every entry the run ever has, the new one's and the retiring
        # one's favoured (picked on a third to two thirds of the questions when pickable).
        self.rows = ["lab-a/model-one@high", "lab-a/model-one@low", "lab-b/model-two",
                     "lab-c/model-new@high"]
        rs = np.random.RandomState(5)
        self.W = (rs.standard_normal((4, 1024)) * 2.0).astype(np.float32)
        self.b = np.array([0.0, 1.5, -1.0, 1.5], np.float32)
        self.data = L.V.B.head_npz(self.rows, self.W, self.b)
        self.hh = hashlib.sha256(self.data).hexdigest()
        self.put_head(self.data)
        self.hidden = R.rehearsal_hidden()

    def reveal(self, eid):
        """The flip run's reveal at `eid` as if this head held the seat: its own menu field,
        questions and list, with the holder picks the product computes on that menu."""
        r = json.loads(json.dumps(self.flip[eid]))
        menu = self.menus.for_reveal(r)
        lst = [q["question_id"] for q in r["questions"]]
        _, picks = menu_v4.picks_and_odds(self.W, self.b, self.rows, menu,
                                          np.stack([self.hidden[q] for q in lst]))
        r["picks_v4"] = {"holder": self.hh, "list": [[q, "x"] for q in lst],
                         "holder_picks": R.holder_doc(self.hh, picks, menu.ids())}
        r["champion"] = {"event": "hold", "champion": self.hh, "bar": self.hh, "detail": []}
        return r, menu, picks

    def step(self, eid):
        r, menu, picks = self.reveal(eid)
        self.put_reveal(r)
        code, out = self.run_main("--parity-reveals", "1", embed=R.rehearsal_embedder())
        self.assertEqual(code, 0, out)
        return out, menu, picks

    def test_join_full_and_retire(self):
        out, m12, picks = self.step("e00000012")
        self.assertIn("SWITCHED", out)
        self.assertEqual(self.pointer()["menu_hash"], m12.hash)
        self.assertNotIn("lab-c/model-new@high", m12.ids())
        # e00000014: lab-c/model-new@high joins, provisional; the head's strongest row is for
        # it, and it is never picked: nothing to re-land.
        out, m14, picks = self.step("e00000014")
        self.assertTrue(m14.entry("lab-c/model-new@high").provisional)
        self.assertNotIn("lab-c/model-new@high", picks)
        self.assertIn("UNCHANGED", out)
        self.assertEqual(self.pointer()["menu_hash"], m12.hash)
        with S.serving("unused", pointer=self.heads / "current.json") as f:
            S.StubBackbone.h = self.hidden[self.flip["e00000014"]["questions"][0]["question_id"]]
            self.assertNotIn("lab-c/model-new@high", f.route("q")[0])
        # e00000016: it is full (and prices and pick means were refreshed): landed again.
        out, m16, picks = self.step("e00000016")
        self.assertFalse(m16.entry("lab-c/model-new@high").provisional)
        self.assertIn("lab-c/model-new@high", picks)
        self.assertIn("SWITCHED", out)
        self.assertEqual(self.pointer()["menu_hash"], m16.hash)
        # e00000017: lab-a/model-one@low is retired: landed again; never picked from here.
        before = set(picks)
        out, m17, picks = self.step("e00000017")
        self.assertIn("lab-a/model-one@low", before)
        self.assertNotIn("lab-a/model-one@low", m17.ids())
        self.assertNotIn("lab-a/model-one@low", picks)
        self.assertEqual(self.pointer()["menu_hash"], m17.hash)
        with S.serving("unused", pointer=self.heads / "current.json") as f:
            for q in self.flip["e00000017"]["questions"][:20]:
                S.StubBackbone.h = self.hidden[q["question_id"]]
                self.assertNotIn("lab-a/model-one@low", f.route("q")[0])
        history = [json.loads(x) for x in (self.heads / "switches.jsonl").read_text().splitlines()]
        self.assertEqual([x["menu_hash"] for x in history], [m12.hash, m16.hash, m17.hash])


if __name__ == "__main__":
    unittest.main()
