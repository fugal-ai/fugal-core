"""Protocol v5 in the product, against what fugal-subnet's own v5 code publishes
(tests/fixtures/v5, scripts/make_v5_fixtures.py): routing at the head's own lam, parity of
the serving path's picks with the subnet's exam_v5.exam_picks, reading the reveal's spec and
seat, landing a v5 champion, and following it with the "not worse" gate.

No network, no backbone: embeddings are the fixtures' own (B.hidden), keyed by route text.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts", REPO / "verify", Path(__file__).parent):
    sys.path.insert(0, str(p))

import test_follow_champion as TF  # noqa: E402
import test_v4_serving as S  # noqa: E402
import v5_reveals as R5  # noqa: E402
from fake_store import FakeStore  # noqa: E402

from fugal import menu_v4, reveal_v5, router, subnet  # noqa: E402

C = R5.CASES
HOLDER, CHALLENGER = R5.HASH["holder"], R5.HASH["challenger"]


def product_picks(name, menu=None):
    rows, W, b, _ = R5.HEADS[name]
    lam = Fraction(C["heads"][name]["lam"])
    return [p or "" for p in menu_v4.picks_and_odds(W, b, rows, menu or R5.MENU, R5.H, lam=lam)[1]]


class Fixtures(unittest.TestCase):
    def test_the_product_rebuilds_the_subnets_heads_menu_and_embeddings(self):
        self.assertEqual(R5.HASH, {k: v["sha256"] for k, v in C["heads"].items()})
        self.assertEqual(R5.MENU.hash, C["menu_sha256"])
        self.assertEqual(R5.B.sha(R5.H), C["H_sha256"])
        self.assertEqual(C["source"]["branch"], "origin/main")


class Parity(unittest.TestCase):
    """The product's pick at the head's own lam equals the subnet's exam_v5.exam_picks."""

    def test_picks_equal_the_subnets_for_both_heads(self):
        for name in ("holder", "challenger"):
            with self.subTest(name):
                self.assertEqual(product_picks(name), C["picks"][R5.HASH[name]])

    def test_and_differ_from_the_benchmark_lambda(self):
        rows, W, b, _ = R5.HEADS["holder"]
        at1 = [p or "" for p in menu_v4.picks_and_odds(W, b, rows, R5.MENU, R5.H, lam=1)[1]]
        self.assertNotEqual(at1, C["picks"][HOLDER])         # the head's own lam is what is read

    def test_the_published_spec_holds_those_picks(self):
        spec = reveal_v5.spec_of(R5.build()[0])
        self.assertEqual(spec["questions"], R5.QIDS)
        self.assertEqual(spec["picks"], C["picks"])

    def test_run_parity_v5_on_the_subnets_spec(self):
        r, src = R5.build("hold")
        store = FakeStore()
        store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "h.npz")
            path.write_bytes(R5.HEADS["holder"][3])
            menus = menu_v4.MenuStore(str(Path(d, "menus")), bucket="fugal-reveals", opener=store.opener)
            res, problems, h, proto = subnet.run_parity_v5(str(path), [("r", r)], R5.embed,
                                                           menus.for_reveal, R5.TEXTS)
        self.assertEqual((problems, h, proto), ([], HOLDER, 5))
        self.assertEqual((res[0].n, res[0].mismatches, res[0].uid), (C["n"], [], 12))

    def test_a_menu_priced_otherwise_than_the_exam_is_refused(self):
        r, src = R5.build("hold")
        costs = r["exam_costs_v5"]["costs"]
        first = sorted(costs)[0]
        costs[first] += 1                                   # one nanodollar off
        store = FakeStore()
        store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "h.npz")
            path.write_bytes(R5.HEADS["holder"][3])
            menus = menu_v4.MenuStore(str(Path(d, "menus")), bucket="fugal-reveals", opener=store.opener)
            res, problems, _, _ = subnet.run_parity_v5(str(path), [("r", r)], R5.embed,
                                                       menus.for_reveal, R5.TEXTS)
            self.assertEqual(res, [])
            self.assertIn("does not price the entries", problems[0])
            r["exam_costs_v5"]["epoch"] = 1                 # costs of another exam
            with self.assertRaises(subnet.ParityError):
                reveal_v5.costs_of(r)


class HeadLambda(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(menu_v4.head_lam_v5(20.0), Fraction(20))
        self.assertEqual(menu_v4.head_lam_v5(0.1), Fraction(0.1))        # the float's exact value
        self.assertEqual(menu_v4.head_lam_v5(menu_v4.HEAD_LAM_MAX_V5), Fraction(menu_v4.HEAD_LAM_MAX_V5))
        for bad in (0, -1, float("nan"), float("inf"), menu_v4.HEAD_LAM_MAX_V5 + 1, "x", None):
            with self.subTest(bad), self.assertRaises(ValueError):
                menu_v4.head_lam_v5(bad)

    def test_load_reads_the_heads_lam_under_v5_only(self):
        rows, W, b, data = R5.HEADS["holder"]
        with tempfile.TemporaryDirectory() as d, TF.T.clean_env():
            path = Path(d, "h.npz")
            path.write_bytes(data)
            h5 = router.load_head_v4(str(path), R5.MENU, protocol=5)
            h4 = router.load_head_v4(str(path), R5.MENU)
            self.assertEqual((h5.lam, h5.protocol, h4.lam, h4.protocol), (20.0, 5, 1.0, 4))
            self.assertEqual(router.load_head_v4(str(path), R5.MENU, router_lambda=3, protocol=5).lam, 3.0)
            with mock.patch.dict(os.environ, {"FUGAL_LAMBDA": "7"}):
                self.assertEqual(router.load_head_v4(str(path), R5.MENU, protocol=5).lam, 7.0)
            path.write_bytes(R5.G.head_npz(rows, W, b, 0.0))
            with self.assertRaises(SystemExit):
                router.load_head_v4(str(path), R5.MENU, protocol=5)
            with self.assertRaises(ValueError):
                router.load_head_v4(str(path), R5.MENU, protocol=3)


class Serving(unittest.TestCase):
    def test_pointer_and_env_set_the_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            h, mh = "a" * 64, "b" * 64
            doc = {"version": subnet.POINTER_VERSION, "head_sha256": h, "head": h + ".npz",
                   "protocol": 5, "menu_hash": mh, "menu": f"menus/{mh}.json"}
            p = Path(d, "current.json")
            p.write_text(json.dumps(doc))
            with mock.patch.object(router, "HEAD_POINTER", str(p)):
                self.assertEqual(router.serving_protocol(), 5)
            doc.pop("menu")
            p.write_text(json.dumps(doc))
            with self.assertRaises(subnet.ParityError):
                subnet.read_pointer(str(p))
        with mock.patch.object(router, "HEAD_POINTER", None):
            for val, want in (("", 4), ("5", 5)):
                with mock.patch.dict(os.environ, {"FUGAL_PROTOCOL": val}):
                    self.assertEqual(router.serving_protocol(), want)
            for bad in ("3", "x"):
                with mock.patch.dict(os.environ, {"FUGAL_PROTOCOL": bad}), self.assertRaises(SystemExit):
                    router.serving_protocol()

    def test_the_server_routes_as_the_subnet_picked(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "h.npz").write_bytes(R5.HEADS["challenger"][3])
            Path(d, "m.json").write_bytes(R5.MENU.raw)
            with S.serving(Path(d, "h.npz"), Path(d, "m.json"), env={"FUGAL_PROTOCOL": "5"}) as f:
                self.assertEqual((f.protocol, f.lam, f.identity["protocol"]), (5, 5.0, 5))
                for q in range(0, C["n"], 7):
                    S.StubBackbone.h = R5.H[q]
                    self.assertEqual(f.route("q")[0][0], C["picks"][CHALLENGER][q] or None, q)


class Reader(unittest.TestCase):
    def test_holder_and_its_picks(self):
        for scenario, holder in (("hold", HOLDER), ("take", CHALLENGER)):
            with self.subTest(scenario):
                r, _ = R5.build(scenario)
                self.assertEqual(reveal_v5.holder_of(r), holder)
                head, picks, prompts, view = reveal_v5.holder_picks(r, R5.TEXTS)
                self.assertEqual(head, holder)
                self.assertEqual([p or "" for _, p in picks], C["picks"][holder])
                self.assertEqual(len(prompts), C["n"])
                self.assertIs(view, r)

    def test_no_spec_no_holder(self):
        r, _ = R5.build()
        self.assertIsNone(reveal_v5.holder_picks({k: v for k, v in r.items() if k != "exam_spec_v5"}))
        r["seat_v5"]["state"]["holder"] = None
        self.assertIsNone(reveal_v5.holder_of(r))

    def test_malformed_specs_are_refused(self):
        def edit_spec(fn):
            def go(r):
                doc = json.loads(r["exam_spec_v5"]["spec"])
                fn(doc)
                text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
                r["exam_spec_v5"].update(spec=text, spec_hash=hashlib.sha256(text.encode()).hexdigest())
            return go
        for name, mutate in {
            "hash": lambda r: r["exam_spec_v5"].update(spec_hash="0" * 64),
            "epoch": lambda r: r["exam_spec_v5"].update(epoch=1),
            "keys": lambda r: r["exam_spec_v5"].pop("spec_hash"),
            "short picks": edit_spec(lambda d: d["picks"][HOLDER].pop()),
            "repeated question": edit_spec(lambda d: d["questions"].__setitem__(1, d["questions"][0])),
        }.items():
            with self.subTest(name):
                r, _ = R5.build()
                mutate(r)
                with self.assertRaises(subnet.ParityError):
                    reveal_v5.holder_picks(r)

    def test_verdict_from_the_subnets_seat_evidence(self):
        take, _ = R5.build("take")
        kind, pts = reveal_v5.verdict(take, CHALLENGER, HOLDER)
        self.assertEqual(kind, "better")
        self.assertEqual(pts, 2.0)                         # 2 S-points a question, the bound
        hold, _ = R5.build("hold")
        self.assertIsNone(reveal_v5.verdict(hold, CHALLENGER, HOLDER))   # did not pass
        self.assertIsNone(reveal_v5.verdict(take, CHALLENGER, "d" * 64))

    def test_v51_state_and_book_fields_are_read_tolerantly(self):
        """fugal-subnet v0.11.0 (protocol v5.1) adds `fallback` and `reverted` to the seat
        state and a fifth (tie-key) field to `heads_v5` rows: the holder still reads, and the
        new fields read when present and default when absent."""
        r, _ = R5.build("take")
        self.assertIsNone(reveal_v5.fallback_of(r))
        self.assertEqual(reveal_v5.reverted_of(r), ())
        r["seat_v5"]["state"].update(fallback=HOLDER, reverted=["e" * 64, "not a hash", 7])
        r["heads_v5"] = {HOLDER: ["5Ck", "5Hk", 100, 9, "ab" * 32],
                         CHALLENGER: ["5Ck2", "5Hk2", 200, 9],
                         "f" * 64: ["5Ck3", "5Hk3", "200", 9],      # malformed: skipped
                         "e" * 64: ["5Ck4", "5Hk4", 1, 2, 3, 4]}    # six fields: skipped
        self.assertEqual(reveal_v5.holder_of(r), CHALLENGER)
        self.assertEqual(reveal_v5.fallback_of(r), HOLDER)
        self.assertEqual(reveal_v5.reverted_of(r), ("e" * 64,))
        self.assertEqual(reveal_v5.heads_of(r), {HOLDER: ("5Ck", "5Hk", 100, 9),
                                                 CHALLENGER: ("5Ck2", "5Hk2", 200, 9)})
        head, _, _, _ = reveal_v5.holder_picks(r, R5.TEXTS)
        self.assertEqual(head, CHALLENGER)
        self.assertEqual(reveal_v5.verdict(r, CHALLENGER, HOLDER)[0], "better")
        r["seat_v5"]["state"]["fallback"] = "nope"
        self.assertIsNone(reveal_v5.fallback_of(r))
        self.assertEqual(reveal_v5.heads_of({}), {})

    def test_pool_file(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(reveal_v5.load_route_texts(R5.pool_file(Path(d, "pool.json"))), R5.TEXTS)
            Path(d, "bad.json").write_text("{}")
            with self.assertRaises(subnet.ParityError):
                reveal_v5.load_route_texts(str(Path(d, "bad.json")))


REAL = REPO / "tests" / "fixtures" / "v5" / "real"


@unittest.skipUnless((REAL / "head.npz").exists(),
                     "the public tree withholds tests/fixtures/v5/real/ (it holds a published miner head)")
class RealFinney(unittest.TestCase):
    """Live finney data (scripts/make_v5_real_fixture.py records it): the reveal of e00026643
    (trimmed to the v5 fields), the menu source it names, a published head, the pinned v5
    embeddings' rows of the first exam questions, and fugal-subnet's own exam_v5.exam_picks
    for that head at several lams on that menu."""

    @classmethod
    def setUpClass(cls):
        import gzip
        import numpy as np
        cls.doc = json.loads((REAL / "picks.json").read_text())
        with gzip.open(REAL / "reveal.json.gz") as f:
            cls.reveal = json.load(f)
        store = FakeStore()
        src = cls.doc["menu_source"]
        store.put(menu_v4.menu_key(70, src), (REAL / f"menu-{src[:16]}.json").read_bytes())
        cls.tmp = tempfile.TemporaryDirectory()
        cls.menu = menu_v4.MenuStore(str(Path(cls.tmp.name, "menus")), bucket="fugal-reveals",
                                     opener=store.opener).for_reveal(cls.reveal)
        with np.load(REAL / "hidden.npz", allow_pickle=False) as z:
            cls.qids, cls.H = [str(q) for q in z["question_ids"].tolist()], np.array(z["H"])
        cls.head = (REAL / "head.npz").read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_shipped_reveal_reads(self):
        r = self.reveal
        self.assertEqual((r["protocol_version"], r["epoch_id"]), (5, self.doc["epoch_id"]))
        holder = reveal_v5.holder_of(r)
        self.assertEqual(holder[:16], "0899d8eb1331f97b")
        self.assertEqual(r["head_hashes"]["185"], holder)
        head, picks, _, view = reveal_v5.holder_picks(r)
        self.assertEqual((head, view), (holder, r))
        self.assertEqual(len(picks), 196)
        full = set(self.menu.full_ids())
        self.assertTrue(all(p in full for _, p in picks))       # every pick is a full entry
        self.assertEqual(r["seat_v5"]["evidence"]["event"], "hold")
        import follow_champion
        self.assertEqual(follow_champion.champion_of(r), holder)

    def test_the_menu_prices_entries_as_the_exam_did(self):
        self.assertEqual(self.menu.hash, self.doc["menu_hash"])
        self.assertEqual(reveal_v5.costs_of(self.reveal), reveal_v5.menu_costs_nd(self.menu))

    def test_a_refused_upgrade_is_read_as_no_verdict(self):
        r = self.reveal
        holder = reveal_v5.holder_of(r)
        other = r["seat_v5"]["evidence"]["heads"]["0f06102a5ce572946ff3f3ddd27c8ef5c70fc8b2294df34c8bc694824be53425"]
        self.assertEqual((other["vs_holder_head"], other["vs_holder"]["passes"]), (holder, False))
        self.assertIsNone(reveal_v5.verdict(r, "0f06102a5ce572946ff3f3ddd27c8ef5c70fc8b2294df34c8bc694824be53425", holder))

    def test_serving_picks_equal_the_subnets_at_every_lam(self):
        import numpy as np
        self.assertEqual(self.qids, self.doc["question_ids"])
        self.assertEqual(hashlib.sha256(self.head).hexdigest(), self.doc["head_sha256"])
        for lam, theirs in sorted(self.doc["picks"].items()):
            with self.subTest(lam=lam), tempfile.TemporaryDirectory() as d:
                with np.load(io.BytesIO(self.head), allow_pickle=False) as z:
                    arrays = {k: z[k] for k in z.files}
                arrays["lam"] = np.asarray(float(lam), dtype=np.float64)
                path = Path(d, "h.npz")
                np.savez(path, **arrays)
                head = router.load_head_v4(str(path), self.menu, protocol=5)
                self.assertEqual(head.lam, float(lam))
                mine = [menu_v4.ranked(head.W, head.b, head.models, self.menu, h, lam=head.lam)[0][0]
                        for h in self.H]
                self.assertEqual(mine, theirs)
        self.assertGreater(len({p for v in self.doc["picks"].values() for p in v}), 10)


class LandV5(unittest.TestCase):
    def setUp(self):
        import land_head
        self.land_head = land_head
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.store = FakeStore()
        self.out, self.cache = self.d / "heads", self.d / "menucache"
        self.pool = R5.pool_file(self.d / "pool.json")

    def tearDown(self):
        self.tmp.cleanup()

    def setup(self, scenario="hold", name="holder", mutate=None, next_reveal=True):
        r, src = R5.build(scenario)
        if mutate:
            mutate(r)
        (self.d / "head.npz").write_bytes(R5.HEADS[name][3])
        (self.d / "reveal.json").write_text(json.dumps(r))
        # The next epoch's reveal: its `menu` field is the menu the exam was picked on
        # (from v5.1.1, reveal_v5.spec_menu_epoch).
        nxt, nsrc = R5.build(scenario, eid=menu_v4.epoch_id(R5.MENU.epoch + 1))
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(nsrc).hexdigest()), nsrc)
        self.reveals = [self.d / "reveal.json"]
        if next_reveal:
            (self.d / "next.json").write_text(json.dumps(nxt))
            self.reveals.append(self.d / "next.json")
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)
        return R5.HASH[name]

    def run_main(self, sha, *extra, pool=True):
        argv = [str(self.d / "head.npz"), "--sha256", sha,
                *[a for p in self.reveals for a in ("--reveal", str(p))],
                "--protocol", "5", "--out-dir", str(self.out), "--cache", "",
                "--menu-cache", str(self.cache), *(["--pool", self.pool] if pool else []), *extra]
        menus = menu_v4.MenuStore(str(self.cache), bucket="fugal-reveals", opener=self.store.opener)
        with mock.patch.dict(os.environ, {}, clear=False), contextlib.redirect_stdout(io.StringIO()) as out:
            os.environ.pop("FUGAL_V5_POOL", None)
            code = self.land_head.main(argv, embed=R5.embed, menus=menus)
        return code, out.getvalue()

    def test_the_holder_lands_with_parity_on_the_subnets_picks(self):
        for scenario, name in (("hold", "holder"), ("take", "challenger")):
            with self.subTest(scenario):
                self.out = self.d / f"heads-{scenario}"
                h = self.setup(scenario, name)
                code, out = self.run_main(h)
                self.assertEqual(code, 0, out)
                rec = json.loads((self.out / f"{h}.landed.json").read_text())
                # Served on the newest scoring reveal's menu (the next epoch's, carried).
                newest = menu_v4.parse(menu_v4.carried(R5.MENU.raw, R5.MENU.epoch + 1))
                self.assertEqual((rec["protocol"], rec["menu_hash"], rec["lam"]),
                                 (5, newest.hash, C["heads"][name]["lam"]))
                self.assertEqual(rec["parity"][0], {"epoch": R5.MENU.epoch_id, "questions": C["n"],
                                                    "equal": C["n"],
                                                    "source": "the exam spec's holder picks"})
                self.assertIn("FUGAL_PROTOCOL=5", out)

    def test_refusals(self):
        def flip(r):
            doc = json.loads(r["exam_spec_v5"]["spec"])
            p = doc["picks"][HOLDER]
            p[0] = next(e for e in R5.MENU.full_ids() if e != p[0])
            text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
            r["exam_spec_v5"].update(spec=text, spec_hash=hashlib.sha256(text.encode()).hexdigest())
        cases = {
            "parity": (dict(mutate=flip), {}, "parity FAILED"),
            "a v4 reveal": (dict(mutate=lambda r: r.update(protocol_version=4)), {}, "v5 reveals only"),
            "not the holder": (dict(name="challenger"), {}, "exam spec's holder picks"),
            "no pool": ({}, dict(pool=False), "--pool"),
        }
        for name, (kw, run_kw, why) in cases.items():
            with self.subTest(name):
                self.store = FakeStore()
                self.cache = self.d / f"menucache-{name[:6]}"
                h = self.setup(**kw)
                code, out = self.run_main(h, **run_kw)
                self.assertEqual(code, 2, out)
                self.assertIn(why, out)
                self.assertFalse(self.out.exists())


class FollowV5(TF.Base):
    def setUp(self):
        super().setUp()
        self.embed = R5.embed
        self.pool = R5.pool_file(self.d / "pool.json")

    def publish(self, scenario, eid, mutate=None):
        r, src = R5.build(scenario)
        r["epoch_id"] = eid            # a later epoch on the same menu state (carried)
        menu = menu_v4.parse(menu_v4.carried(R5.MENU.raw, menu_v4.epoch_index(eid)))
        r["menu"]["epoch"], r["menu"]["hash"] = eid, menu.hash
        if mutate:
            mutate(r)
        self.put_reveal(r)
        for name in ("holder", "challenger"):
            self.put_head(R5.HEADS[name][3])
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)

    def main(self, *extra):
        return self.run_main("--pool", self.pool, *extra)

    def test_a_v5_holder_is_followed_and_served_as_picked(self):
        self.publish("hold", TF.epoch(30000))
        code, out = self.main()
        # The newest reveal's exam was picked on the NEXT epoch's menu (v5.1.1): not
        # published yet, so parity waits, without refusing the head.
        self.assertEqual(code, 0, out)
        self.assertIn("WAITING", out)
        self.assertIsNone(self.pointer())
        self.publish("hold", TF.epoch(30001))
        code, out = self.main()
        self.assertEqual(code, 0, out)
        p = self.pointer()
        self.assertEqual((p["head_sha256"], p["protocol"]), (HOLDER, 5))
        with S.serving("unused", pointer=self.heads / "current.json") as f:
            self.assertEqual((f.protocol, f.lam), (5, 20.0))
            for q in (0, 9, 33, 70):
                S.StubBackbone.h = R5.H[q]
                self.assertEqual(f.route("q")[0][0], C["picks"][HOLDER][q] or None)

    def test_a_take_switches_and_the_gate_reports_the_bound(self):
        self.publish("hold", TF.epoch(30000))
        self.publish("hold", TF.epoch(30001))
        self.assertEqual(self.main()[0], 0)
        self.publish("take", TF.epoch(30002))
        self.publish("take", TF.epoch(30003))
        code, out = self.main()
        self.assertEqual(code, 0, out)
        self.assertIn("beat the served", out)
        self.assertIn("+2.00 S-points bound", out)
        self.assertEqual(self.pointer()["head_sha256"], CHALLENGER)

    def worse(self, r):
        """Hand-made (the subnet never seats a head shown worse): the evidence says the
        served holder was shown better than the new one."""
        ev = r["seat_v5"]["evidence"]
        d = ev["heads"][CHALLENGER]
        d.pop("vs_holder", None)
        d["holder_over_upgrade"] = {"n": 2000, "lower": 500000, "passes": True}
        ev["holder_before"] = HOLDER

    def test_the_gate_holds_a_champion_shown_worse(self):
        self.publish("hold", TF.epoch(30000))
        self.publish("hold", TF.epoch(30001))
        self.assertEqual(self.main()[0], 0)
        self.publish("take", TF.epoch(30002), mutate=self.worse)
        self.publish("take", TF.epoch(30003), mutate=self.worse)
        code, out = self.main()
        self.assertEqual(code, 0, out)
        self.assertIn("HELD", out)
        self.assertEqual(self.pointer()["head_sha256"], HOLDER)
        code, out = self.main("--gate", "off")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.pointer()["head_sha256"], CHALLENGER)


if __name__ == "__main__":
    unittest.main()
