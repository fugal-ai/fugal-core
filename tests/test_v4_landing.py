"""Landing a protocol v4 head: land_head.py --protocol 4 and v4 parity.

The reveals here are in the final v4 format (tests/v4_reveals.py): `models` = the menu's
entry ids, `menu: {epoch, hash, source}` (the store holds the source, from which the epoch's
menu is rebuilt), and `picks_v4.holder_picks` is the document the subnet's own
picks_v4.holder_picks_doc made from picks_v4.challenge_picks (tests/fixtures/v4). Menus come
from a fake bucket. No network, no backbone: embeddings are the fixtures' own.
"""
import base64
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "verify"))
sys.path.insert(0, str(Path(__file__).parent))

import test_v4_menu as V  # noqa: E402
import v4_reveals as R  # noqa: E402
from fake_store import FakeStore  # noqa: E402

from fugal import menu_v4, subnet  # noqa: E402

UID = R.UID


def case(variant, kind):
    return next(x for x in V.CASES["cases"] if tuple(x["case"][:2]) == (variant, kind)
                and x["case"][4] is None)


def make_reveal_v4(c, back=2, **kw):
    """(reveal, embed, menu, head bytes, source bytes) for a fixture case: the subnet's own
    holder-pick document over the case's questions."""
    raw, rows, W, b, H, _ = V.B.case_inputs(V.MENUS, tuple(c["case"]))
    menu = menu_v4.parse(raw)
    head = V.B.head_npz(rows, W, b, means=(c["case"][1] == "few"))
    h = hashlib.sha256(head).hexdigest()
    assert h == c["head_sha256"] == c["holder_picks"]["head"]
    reveal, src = R.build(menu, h, json.loads(json.dumps(c["holder_picks"])), len(H), back=back, **kw)
    return reveal, R.embedder(H), menu, head, src


def flip_pick(reveal, i):
    """The published holder pick of list question i, changed to another entry."""
    doc = reveal["picks_v4"]["holder_picks"]
    picks = bytearray(base64.b64decode(doc["picks"]))
    picks[i] = (picks[i] + 1) % len(reveal["models"])
    doc["picks"] = base64.b64encode(bytes(picks)).decode()


class LandV4(unittest.TestCase):
    def setUp(self):
        import land_head
        self.land_head = land_head
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.store = FakeStore()
        self.out = self.d / "heads"
        self.cache = self.d / "menucache"

    def tearDown(self):
        self.tmp.cleanup()

    def setup_case(self, c, publish_menu=True, mutate=None, back=2):
        reveal, embed, menu, head, src = make_reveal_v4(c, back=back)
        if mutate:
            mutate(reveal)
        h = hashlib.sha256(head).hexdigest()
        (self.d / "head.npz").write_bytes(head)
        (self.d / "reveal.json").write_text(json.dumps(reveal))
        if publish_menu:
            self.store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)
        return h, embed, menu

    def run_main(self, h, embed, *extra):
        argv = [str(self.d / "head.npz"), "--sha256", h, "--reveal", str(self.d / "reveal.json"),
                "--protocol", "4", "--out-dir", str(self.out), "--cache", "",
                "--menu-cache", str(self.cache), *extra]
        menus = menu_v4.MenuStore(str(self.cache), bucket="fugal-reveals", opener=self.store.opener)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = self.land_head.main(argv, embed=embed, menus=menus)
        return code, out.getvalue()

    def test_a_v4_head_with_rows_off_the_menu_lands_with_its_menu(self):
        h, embed, menu = self.setup_case(case("seed", "extra"))
        code, out = self.run_main(h, embed)
        self.assertEqual(code, 0, out)
        rec = json.loads((self.out / f"{h}.landed.json").read_text())
        self.assertEqual((rec["protocol"], rec["menu_hash"], rec["menu_epoch"], rec["uid"]),
                         (4, menu.hash, menu.epoch_id, UID))
        self.assertIsNone(rec["cost_profile_id"])
        self.assertEqual(rec["parity"][0], {"epoch": menu.epoch_id, "source": "picks_v4.holder_picks",
                                            "questions": 72, "equal": 72})
        # The menu was rebuilt from its source (two epochs earlier) and written beside the head.
        self.assertEqual((self.out / "menus" / f"{menu.hash}.json").read_bytes(), menu.raw)
        self.assertIn(f"FUGAL_MENU={self.out / 'menus' / (menu.hash + '.json')}", out)
        self.assertIn("row(s) off the menu, ignored", out)

    def test_a_head_missing_rows_lands(self):
        h, embed, _ = self.setup_case(case("half_without_pick", "missing"))
        code, out = self.run_main(h, embed)
        self.assertEqual(code, 0, out)

    def test_a_head_with_rows_for_provisional_entries_lands_and_never_picks_them(self):
        c = case("joined", "all")
        self.assertGreater(c["picks_if_provisional_were_pickable_differ"], 0)
        h, embed, menu = self.setup_case(c, back=0)
        code, out = self.run_main(h, embed)
        self.assertEqual(code, 0, out)
        self.assertIn("3 row(s) for provisional entries, not read until they are full", out)
        provisional = {e.id for e in menu.entries if e.provisional}
        self.assertEqual(len(provisional), 3)
        self.assertFalse(provisional & set(c["picks"]))

    def test_a_holder_without_a_uid_this_epoch_lands(self):
        c = case("seed", "all")
        reveal, embed, menu, head, src = make_reveal_v4(c, uid=None)
        (self.d / "head.npz").write_bytes(head)
        (self.d / "reveal.json").write_text(json.dumps(reveal))
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)
        code, out = self.run_main(hashlib.sha256(head).hexdigest(), embed)
        self.assertEqual(code, 0, out)
        self.assertIsNone(json.loads((self.out / f"{c['head_sha256']}.landed.json").read_text())["uid"])

    def test_parity_failure_is_refused_and_nothing_written(self):
        h, embed, _ = self.setup_case(case("seed", "all"), mutate=lambda r: flip_pick(r, 5))
        code, out = self.run_main(h, embed)
        self.assertEqual(code, 2)
        self.assertIn("parity FAILED", out)
        self.assertFalse(self.out.exists())

    def test_a_pick_past_the_published_prompts_is_not_checked(self):
        """Only the slice's prompts are published; a list question without one is not read."""
        h, embed, _ = self.setup_case(case("seed", "all"), mutate=lambda r: flip_pick(r, 95))
        code, out = self.run_main(h, embed)
        self.assertEqual(code, 0, out)

    def test_refusals(self):
        c = case("seed", "all")

        def other_source_epoch(r):
            r["menu"]["source"]["epoch"] = menu_v4.epoch_id(menu_v4.epoch_index(r["epoch_id"]) - 1)

        def other_head(r):
            r["picks_v4"]["holder_picks"]["head"] = "f" * 64
        cases = {
            "menu not published": (dict(publish_menu=False), "unavailable"),
            "models are not the menu": (dict(mutate=lambda r: r["models"].reverse()), "entry list"),
            "a v3 reveal": (dict(mutate=lambda r: r.update(protocol_version=3)), "v4 reveals only"),
            "other identity": (dict(mutate=lambda r: r.update(routing_protocol="0" * 64)), "identity"),
            "no menu field": (dict(mutate=lambda r: r.pop("menu")), "names no menu"),
            "a draft menu field": (dict(mutate=lambda r: r["menu"].pop("source")), "names no menu"),
            "a source of another epoch": (dict(mutate=other_source_epoch), "is the menu of epoch"),
            "holder picks of another head": (dict(mutate=other_head), "picks_v4.holder_picks"),
            "no holder picks": (dict(mutate=lambda r: r["picks_v4"].update(holder_picks={})),
                                "picks_v4.holder_picks"),
            "holder picks not base64": (dict(mutate=lambda r: r["picks_v4"]["holder_picks"].update(
                picks="!!")), "picks_v4.holder_picks"),
        }
        for name, (kw, why) in cases.items():
            with self.subTest(name):
                self.store = FakeStore()
                self.cache = self.d / f"menucache-{len(name)}-{name[:5]}"
                h, embed, _ = self.setup_case(c, **kw)
                code, out = self.run_main(h, embed)
                self.assertEqual(code, 2, out)
                self.assertIn(why, out)
                self.assertFalse(self.out.exists())
        h, embed, _ = self.setup_case(c)
        self.assertEqual(self.run_main("0" * 64, embed)[0], 2)
        code, out = self.run_main(h, embed, "--install-default")
        self.assertEqual(code, 2)
        self.assertIn("--install-default", out)

    def test_verify_subnet_parity_checks_v4_heads_on_their_menus(self):
        import verify_subnet_parity as vsp
        h, embed, menu = self.setup_case(case("seed", "extra"))
        reveal = json.loads((self.d / "reveal.json").read_text())
        menus = menu_v4.MenuStore(str(self.cache), bucket="fugal-reveals", opener=self.store.opener)
        with contextlib.redirect_stdout(io.StringIO()):
            rows, problems = vsp.check([str(self.d / "head.npz")], [("r", reveal)], embed, menus=menus)
        self.assertEqual(problems, [])
        self.assertEqual([(r["protocol"], r["n"], r["mismatches"]) for r in rows], [(4, 72, 0)])


class HolderPicksDecoder(unittest.TestCase):
    """subnet.holder_picks reads the document picks_v4.holder_picks_doc wrote, strictly."""

    def test_every_fixture_document_decodes_to_the_subnets_picks(self):
        for c in V.CASES["cases"]:
            with self.subTest(c["case"][:3]):
                reveal = {"models": c["entries"], "picks_v4": {
                    "list": [[f"q{i}", "x"] for i in range(len(c["picks"]))],
                    "holder_picks": c["holder_picks"]}}
                head, got = subnet.holder_picks(reveal)
                self.assertEqual(head, c["head_sha256"])
                self.assertEqual([p for _, p in got], c["picks"])

    def test_malformed_documents(self):
        good = {"models": ["a", "b"], "picks_v4": {"list": [["q0", "x"], ["q1", "x"]],
                "holder_picks": {"head": "a" * 64, "picks": base64.b64encode(b"\x00\xff").decode()}}}
        self.assertEqual(subnet.holder_picks(good)[1], [("q0", "a"), ("q1", None)])
        self.assertIsNone(subnet.holder_picks({"picks_v4": {"holder_picks": {}}}))
        self.assertIsNone(subnet.holder_picks({}))

        def bad(fn):
            r = json.loads(json.dumps(good))
            fn(r)
            return r
        for name, r in {
            "index past models": bad(lambda r: r["picks_v4"]["holder_picks"].update(
                picks=base64.b64encode(b"\x02\x00").decode())),
            "below -1": bad(lambda r: r["picks_v4"]["holder_picks"].update(
                picks=base64.b64encode(b"\xfe\x00").decode())),
            "length": bad(lambda r: r["picks_v4"]["holder_picks"].update(
                picks=base64.b64encode(b"\x00").decode())),
            "head": bad(lambda r: r["picks_v4"]["holder_picks"].update(head="A" * 64)),
            "extra key": bad(lambda r: r["picks_v4"]["holder_picks"].update(x=1)),
            "list repeats": bad(lambda r: r["picks_v4"].update(list=[["q0", "x"], ["q0", "x"]])),
            "list shape": bad(lambda r: r["picks_v4"].update(list=[["q0"], ["q1", "x"]])),
            "not base64": bad(lambda r: r["picks_v4"]["holder_picks"].update(picks="a b")),
            "block": bad(lambda r: r.update(picks_v4=[])),
        }.items():
            with self.subTest(name), self.assertRaises(subnet.ParityError):
                subnet.holder_picks(r)
        self.assertIsNone(subnet.holder_of(bad(lambda r: r.update(picks_v4=[]))))


class RehearsalReveals(unittest.TestCase):
    """The reveals the subnet's shipped validator loop wrote in its offline rehearsal
    (tests/fixtures/v4/rehearsal): every published holder pick, on all 1,000 list questions,
    equals the product's pick on the menu rebuilt from the reveal's source."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_product_reproduces_every_published_holder_pick(self):
        hidden = R.rehearsal_hidden()
        menus = R.rehearsal_menus(self.tmp.name)
        total, reveals = 0, 0
        for eid, reveal in R.rehearsal("seat-take"):
            published = subnet.holder_picks(reveal)
            if published is None:
                self.assertIsNone(reveal["champion"]["champion"])
                continue
            head_hash, picks = published
            self.assertEqual(head_hash, reveal["champion"]["champion"])
            menu = menus.for_reveal(reveal)
            self.assertEqual(subnet.reveal_protocol_v4(reveal, menu), 4)
            self.assertNotEqual(reveal["menu"]["source"]["hash"], menu.hash)   # a carried menu
            data = (R.REHEARSAL / "heads" / f"{head_hash}.npz").read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), head_hash)
            from fugal import success_contract as c
            z = c.load_v4(data)
            H = np.stack([hidden[q] for q, _ in picks])
            _, mine = menu_v4.picks_and_odds(z["W"], z["b"], [str(m) for m in z["models"]], menu, H)
            with self.subTest(eid):
                self.assertEqual(list(mine), [p for _, p in picks])
            total += len(picks)
            reveals += 1
        self.assertEqual(reveals, 6)
        self.assertEqual(total, 6000)

    def test_run_parity_v4_on_the_rehearsal_reveals(self):
        menus = R.rehearsal_menus(self.tmp.name)
        embed = R.rehearsal_embedder()
        reveals = [(eid, r) for eid, r in R.rehearsal("seat-take")]
        for head_hash in {subnet.holder_of(r) for _, r in reveals} - {None}:
            path = R.REHEARSAL / "heads" / f"{head_hash}.npz"
            results, problems, h, version = subnet.run_parity_v4(str(path), reveals, embed,
                                                                 menus.for_reveal)
            with self.subTest(head_hash[:12]):
                self.assertEqual((problems, h, version), ([], head_hash, 4))
                self.assertTrue(results and all(r.ok and r.n == 200 for r in results))


if __name__ == "__main__":
    unittest.main()
