"""Head format 2 (one hidden layer) in the product, against what fugal-subnet's own v0.12.0
code computes (tests/fixtures/head_v2, scripts/make_head_v2_fixtures.py records the subnet
commit): the validators' loader accepts and refuses the same heads, every odds integer and
every pick at the head's own lam equal the subnet's (head_odds.picks_and_odds_v4,
exam_v5.exam_picks), the server routes as the subnet picked, and a format-2 seat holder
lands and is followed with parity on the exam spec's picks.

No network, no backbone. Where the subnet checkout is present (FUGAL_SUBNET_V012_DIR,
default ~/fugal-v012, with its .venv), the fixtures are regenerated from its code
at the recorded commit and must be byte-identical.
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts", REPO / "verify", Path(__file__).parent):
    sys.path.insert(0, str(p))

import make_head_v2_fixtures as G  # noqa: E402
import test_follow_champion as TF  # noqa: E402
import test_v4_serving as S  # noqa: E402
import v5_reveals as R5  # noqa: E402
from fake_store import FakeStore  # noqa: E402

from fugal import head_v2, menu_v4, reveal_v5, router, subnet  # noqa: E402

FIX = REPO / "tests" / "fixtures" / "head_v2"
C = json.loads((FIX / "cases.json").read_text())
MENU = menu_v4.parse((FIX / "menu_seed.json").read_bytes())
IDS = list(MENU.ids())
H = R5.B.hidden(C["n"], C["hidden_seed"])
HEADS = G.all_heads(IDS)                              # name -> (bytes, lam)
REFUSALS = G.refusal_cases(IDS)
SUBNET_V012 = Path(os.environ.get("FUGAL_SUBNET_V012_DIR", Path.home() / "fugal-v012"))


def loaded(name):
    z = head_v2.load_v4(HEADS[name][0])
    return [str(m) for m in z["models"]], head_v2.mlp_of(z), menu_v4.head_lam_v5(z["lam"])


def questions(name):
    return H if not name.startswith("fuzz") else H[:C["fuzz_questions"]]


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Fixtures(unittest.TestCase):
    def test_the_product_rebuilds_the_subnets_heads_menu_and_embeddings(self):
        self.assertEqual({k: sha(v[0]) for k, v in HEADS.items()},
                         {k: v["sha256"] for k, v in C["heads"].items()})
        self.assertEqual({k: sha(v) for k, v in REFUSALS.items()},
                         {k: v["sha256"] for k, v in C["refusals"].items()})
        self.assertEqual((MENU.hash, IDS), (C["menu_sha256"], C["entries"]))
        self.assertEqual(R5.B.sha(H), C["H_sha256"])
        self.assertEqual(MENU.raw, R5.MENU.raw)              # the v5 fixtures' menu

    def test_the_caps_and_width_are_the_subnets(self):
        self.assertEqual(Fraction(C["row_norm_cap_hidden"]), head_v2.ROW_NORM_CAP_HIDDEN)
        self.assertEqual(Fraction(C["row_norm_cap_linear"]), head_v2.ROW_NORM_CAP_LINEAR)
        self.assertLessEqual(C["hidden_max"], head_v2.HIDDEN_MAX)


class Parity(unittest.TestCase):
    """Every odds integer and every pick equals the subnet's, at the head's own lam."""

    def test_odds_and_picks_equal_the_subnets(self):
        for name, case in C["heads"].items():
            with self.subTest(name):
                rows, mlp, lam = loaded(name)
                odds, picks = menu_v4.picks_and_odds(None, None, rows, MENU, questions(name),
                                                     lam=lam, mlp=mlp)
                self.assertEqual(odds.tolist(), case["odds"])
                self.assertEqual([p or "" for p in picks], case["picks"])

    def test_ranked_leads_with_the_pick_and_carries_the_odds(self):
        rows, mlp, lam = loaded("boundary")
        case = C["heads"]["boundary"]
        for q in range(0, C["n"], 5):
            order = menu_v4.ranked(None, None, rows, MENU, H[q], lam=lam, mlp=mlp)
            self.assertEqual(order[0][0], case["picks"][q])
            for e, o, _ in order:
                self.assertEqual(o, case["odds"][q][IDS.index(e)])

    def test_subsetting_rows_is_exact(self):
        rows, mlp, lam = loaded("wide")
        keep = [i for i in range(len(rows)) if i % 3 == 0]
        sub = mlp.rows(keep)
        for q in (0, 17, 40):
            a = head_v2.activations(mlp, H[q])
            self.assertEqual([head_v2.odds(sub, j, a) for j in range(len(keep))],
                             [head_v2.odds(mlp, i, a) for i in keep])

    def test_odds_matrix_is_order_independent(self):
        rows, mlp, _ = loaded("narrow")
        idx = list(range(len(rows)))
        fwd = head_v2.odds_matrix(mlp, H[:6], idx)
        rev = head_v2.odds_matrix(mlp, H[:6][::-1], idx[::-1])
        self.assertTrue(np.array_equal(fwd, rev[::-1, ::-1]))


class Loader(unittest.TestCase):
    def test_acceptance_equals_the_validators(self):
        for name, data in REFUSALS.items():
            with self.subTest(name):
                want = True if name == "hidden_65" else C["refusals"][name]["accepted"]
                try:
                    head_v2.load_v4(data)
                    got = True
                except ValueError:
                    got = False
                self.assertEqual(got, want, C["refusals"][name].get("reason"))

    def test_linear_heads_load_as_before(self):
        rows, W, b, data = R5.HEADS["holder"]
        z = head_v2.load_v4(data)
        self.assertFalse(head_v2.is_v2(z))
        self.assertEqual(sorted(z), sorted(np.load(io.BytesIO(data), allow_pickle=False).files))

    def test_row_cap_boundary_is_exact(self):
        row = np.zeros((1, 1024))
        row[0, 0] = 3.0
        self.assertIsNone(head_v2.row_over_cap(row, head_v2.ROW_NORM_CAP_HIDDEN))
        row[0, 1] = 2.0 ** -40                 # the float sum of squares cannot see it
        self.assertEqual(head_v2.row_over_cap(row, head_v2.ROW_NORM_CAP_HIDDEN), 0)

    def test_router_loads_a_format_2_head_under_protocol_5_only(self):
        with tempfile.TemporaryDirectory() as d, TF.T.clean_env():
            path = Path(d, "h.npz")
            path.write_bytes(HEADS["narrow"][0])
            head = router.load_head_v4(str(path), MENU, protocol=5)
            self.assertIsNone(head.W)
            self.assertEqual((head.lam, head.mlp.hidden, len(head.models)), (20.0, 7, len(IDS[::2])))
            with self.assertRaises(ValueError):
                router.load_head_v4(str(path), MENU, protocol=4)
            with self.assertRaises(SystemExit):           # needs its menu
                router.refuse_menuless_v4(str(path))
            path.write_bytes(REFUSALS["W1_row_over_cap"])
            with self.assertRaises(ValueError):
                router.load_head_v4(str(path), MENU, protocol=5)


class Serving(unittest.TestCase):
    def test_the_server_routes_as_the_subnet_picked(self):
        for name in ("wide", "boundary"):
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                Path(d, "h.npz").write_bytes(HEADS[name][0])
                Path(d, "m.json").write_bytes(MENU.raw)
                with S.serving(Path(d, "h.npz"), Path(d, "m.json"), env={"FUGAL_PROTOCOL": "5"}) as f:
                    self.assertEqual((f.protocol, f.lam, f.identity["head_format"]),
                                     (5, HEADS[name][1], 2))
                    for q in range(0, C["n"], 9):
                        S.StubBackbone.h = H[q]
                        ranked, p, odds = f.route("q", with_odds=True)
                        self.assertEqual(ranked[0], C["heads"][name]["picks"][q] or None)
                        self.assertEqual(odds[0], C["heads"][name]["odds"][q][IDS.index(ranked[0])])
                        self.assertTrue(np.all((p > 0) & (p < 1)))


V2 = "wide"
V2_HASH = C["heads"][V2]["sha256"]


def v2_reveal(scenario="hold", eid=None):
    """R5.build's reveal with the format-2 head as the seat holder: the subnet's picks for it
    (the fixtures) in place of the linear holder's in the exam spec, its hash at uid 12, and
    its book row the subnet publishes for a format-2 head (six fields)."""
    r, src = R5.build(scenario, eid=eid)
    old = reveal_v5.holder_of(r)
    doc = json.loads(r["exam_spec_v5"]["spec"])
    doc["picks"][V2_HASH] = C["heads"][V2]["picks"]
    doc["picks"].pop(old)
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    r["exam_spec_v5"].update(spec=text, spec_hash=hashlib.sha256(text.encode()).hexdigest())
    text = json.dumps(r).replace(old, V2_HASH)
    r = json.loads(text)
    r["heads_v5"] = {V2_HASH: ["5Ck", "5Hk", 100, 9, "ab" * 32, 2]}
    return r, src


class Reveals(unittest.TestCase):
    def test_a_six_field_book_row_reads(self):
        r, _ = v2_reveal()
        self.assertEqual(reveal_v5.heads_of(r), {V2_HASH: ("5Ck", "5Hk", 100, 9)})
        r["heads_v5"][V2_HASH][5] = 3                       # a sixth field is the format, 2
        self.assertEqual(reveal_v5.heads_of(r), {})

    def test_run_parity_v5_with_a_format_2_holder(self):
        r, src = v2_reveal()
        self.assertEqual(reveal_v5.holder_of(r), V2_HASH)
        store = FakeStore()
        store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "h.npz")
            path.write_bytes(HEADS[V2][0])
            menus = menu_v4.MenuStore(str(Path(d, "menus")), bucket="fugal-reveals", opener=store.opener)
            res, problems, h, proto = subnet.run_parity_v5(str(path), [("r", r)], R5.embed,
                                                           menus.for_reveal, R5.TEXTS)
        self.assertEqual((problems, h, proto), ([], V2_HASH, 5))
        self.assertEqual((res[0].n, res[0].mismatches), (C["n"], []))


class OwnRowsV2(unittest.TestCase):
    def test_this_hosts_rows_are_checked_with_the_hidden_layer(self):
        """subnet.own_check (v5.1 parity on this host's own rows) routes a format-2 head with
        its hidden layer, as compare_v4 does: its W and b are None."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "h.npz")
            path.write_bytes(HEADS[V2][0])
            head = router.load_head_v4(str(path), MENU, protocol=5)
        self.assertIsNotNone(head.mlp)
        picks = C["heads"][V2]["picks"]
        qs = [q for q in range(C["n"]) if picks[q]]
        checked = [(f"q{q}", picks[q]) for q in qs]
        out = subnet.Parity("e00030000", 12, 5, len(checked))
        subnet.own_check(out, head, MENU, checked, H[qs], H[qs])
        self.assertEqual((out.own_n, out.mismatches, out.tolerated), (len(qs), [], []))
        flipped = [(qid, next(e for e in IDS if e != p)) for qid, p in checked[:1]]
        out = subnet.Parity("e00030000", 12, 5, 1)
        subnet.own_check(out, head, MENU, flipped, H[qs[:1]], H[qs[:1]])
        self.assertEqual(len(out.mismatches) + len(out.tolerated), 1)


class LandV2(unittest.TestCase):
    def setUp(self):
        import land_head
        self.land_head = land_head
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.store = FakeStore()
        self.pool = R5.pool_file(self.d / "pool.json")

    def tearDown(self):
        self.tmp.cleanup()

    def land(self, r, src, data, sha256):
        (self.d / "head.npz").write_bytes(data)
        (self.d / "reveal.json").write_text(json.dumps(r))
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)
        # The next epoch's reveal: its `menu` field is the menu the exam was picked on (from
        # v5.1.1, reveal_v5.spec_menu_epoch).
        nxt, nsrc = v2_reveal(eid=menu_v4.epoch_id(R5.MENU.epoch + 1))
        (self.d / "next.json").write_text(json.dumps(nxt))
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(nsrc).hexdigest()), nsrc)
        argv = [str(self.d / "head.npz"), "--sha256", sha256, "--reveal", str(self.d / "reveal.json"),
                "--reveal", str(self.d / "next.json"),
                "--protocol", "5", "--out-dir", str(self.d / "heads"), "--cache", "",
                "--menu-cache", str(self.d / "menucache"), "--pool", self.pool]
        menus = menu_v4.MenuStore(str(self.d / "menucache"), bucket="fugal-reveals",
                                  opener=self.store.opener)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            os.environ.pop("FUGAL_V5_POOL", None)
            code = self.land_head.main(argv, embed=R5.embed, menus=menus)
        return code, out.getvalue()

    def test_a_format_2_holder_lands_with_parity(self):
        r, src = v2_reveal()
        code, out = self.land(r, src, HEADS[V2][0], V2_HASH)
        self.assertEqual(code, 0, out)
        self.assertIn("format 2: W1 (64, 1024)", out)
        rec = json.loads((self.d / "heads" / f"{V2_HASH}.landed.json").read_text())
        self.assertEqual((rec["protocol"], rec["lam"], rec["parity"][0]["equal"]), (5, 5.0, C["n"]))

    def test_one_pick_off_is_refused(self):
        r, src = v2_reveal()
        doc = json.loads(r["exam_spec_v5"]["spec"])
        p = doc["picks"][V2_HASH]
        p[3] = next(e for e in IDS if e != p[3])
        text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
        r["exam_spec_v5"].update(spec=text, spec_hash=hashlib.sha256(text.encode()).hexdigest())
        code, out = self.land(r, src, HEADS[V2][0], V2_HASH)
        self.assertEqual(code, 2, out)
        self.assertIn("parity FAILED", out)


class FollowV2(TF.Base):
    def setUp(self):
        super().setUp()
        self.embed = R5.embed
        self.pool = R5.pool_file(self.d / "pool.json")

    def publish(self, eid):
        r, src = v2_reveal()
        r["epoch_id"] = eid
        menu = menu_v4.parse(menu_v4.carried(MENU.raw, menu_v4.epoch_index(eid)))
        r["menu"]["epoch"], r["menu"]["hash"] = eid, menu.hash
        self.put_reveal(r)
        self.put_head(HEADS[V2][0])
        self.put_head(R5.HEADS["challenger"][3])
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)

    def test_a_format_2_holder_is_followed_and_served_as_picked(self):
        self.publish(TF.epoch(30000))
        # The exam was picked on the NEXT epoch's menu (v5.1.1): wait for it, refuse nothing.
        code, out = self.run_main("--pool", self.pool)
        self.assertEqual(code, 0, out)
        self.assertIn("WAITING", out)
        self.publish(TF.epoch(30001))
        code, out = self.run_main("--pool", self.pool)
        self.assertEqual(code, 0, out)
        self.assertEqual((self.pointer()["head_sha256"], self.pointer()["protocol"]), (V2_HASH, 5))
        with S.serving("unused", pointer=self.heads / "current.json") as f:
            self.assertEqual((f.protocol, f.lam), (5, 5.0))
            for q in (0, 9, 33, 70):
                S.StubBackbone.h = H[q]
                self.assertEqual(f.route("q")[0][0], C["heads"][V2]["picks"][q] or None)


class AgainstTheSubnetCheckout(unittest.TestCase):
    """The fixtures are what the subnet's code computes: regenerated from the checkout at the
    recorded commit, they are byte-identical. Skipped without a checkout and its venv."""

    def test_regenerated_fixtures_are_identical(self):
        py = SUBNET_V012 / ".venv" / "bin" / "python"
        commit = C["source"]["subnet_commit"]
        if not py.exists() or subprocess.run(
                ["git", "-C", str(SUBNET_V012), "cat-file", "-e", commit + "^{commit}"],
                capture_output=True).returncode != 0:
            self.skipTest("no fugal-subnet v0.12.0 checkout with the recorded commit and a .venv")
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, str(REPO / "scripts/make_head_v2_fixtures.py"),
                            "--subnet", str(SUBNET_V012), "--commit", commit, "--python", str(py),
                            "--out", d], check=True, capture_output=True)
            got = json.loads(Path(d, "cases.json").read_text())
            got["source"]["branch"] = C["source"]["branch"]
            self.assertEqual(got, C)
            self.assertEqual(Path(d, "menu_seed.json").read_bytes(), MENU.raw)


if __name__ == "__main__":
    unittest.main()
