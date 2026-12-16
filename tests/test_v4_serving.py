"""Serving a protocol v4 head: menu-priced, menu-called, picks equal to the subnet's.

No network, no API key, no backbone (FugalRouter is replaced by a stub that returns a fixed
embedding). The embeddings and expected picks come from tests/fixtures/v4 (the subnet's own
picks_and_odds_v4 at the pinned commit), so `Fugal.route()` is checked against the subnet,
not against the product's own helper.
"""
import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from fugal import menu_v4, router, subnet
from fugal import success_contract as c

sys.path.insert(0, str(Path(__file__).parent))
import test_v4_menu as V  # noqa: E402

CASE = next(x for x in V.CASES["cases"] if x["case"][1] == "extra")       # rows off the menu too
MISSING = next(x for x in V.CASES["cases"] if x["case"][1] == "missing")


class StubBackbone:
    """Stands in for FugalRouter: hidden() returns whatever `h` is set to."""
    h = None

    def __init__(self, *a, **k):
        self.success_profile = k.get("success_profile")

    def hidden(self, msgs):
        out = mock.Mock()
        out.float.return_value.cpu.return_value.numpy.return_value = StubBackbone.h
        return out


def write_case(d, case):
    raw, rows, W, b, H, lam = V.B.case_inputs(V.MENUS, tuple(case["case"]))
    head = Path(d, "head.npz")
    head.write_bytes(V.B.head_npz(rows, W, b))
    menu = Path(d, "menu.json")
    menu.write_bytes(raw)
    return head, menu, H, rows


@contextlib.contextmanager
def serving(head, menu=None, pointer=None, env=None):
    """router.Fugal() built by its own __init__ with these paths, no overrides, a stub backbone."""
    with tempfile.TemporaryDirectory() as model_dir, \
            mock.patch.dict(os.environ, {"FUGAL_MODEL": model_dir, **(env or {})}), \
            mock.patch.object(router, "HEAD", str(head)), \
            mock.patch.object(router, "MENU", str(menu) if menu else None), \
            mock.patch.object(router, "HEAD_POINTER", str(pointer) if pointer else None), \
            mock.patch.object(router, "FugalRouter", StubBackbone):
        for k in ("FUGAL_PRICES", "FUGAL_LAMBDA", "FUGAL_MODELS"):
            if k not in (env or {}):
                os.environ.pop(k, None)
        yield router.Fugal()


class ServingAV4Head(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.head, self.menu_path, self.H, self.rows = write_case(self.tmp.name, CASE)
        self.menu = menu_v4.parse(self.menu_path.read_bytes())

    def tearDown(self):
        self.tmp.cleanup()

    def test_routes_exactly_as_the_subnet_picked(self):
        with serving(self.head, self.menu_path) as f:
            self.assertEqual((f.protocol, f.head_format, f.lam), (4, c.CONTRACT, 1.0))
            for q in range(len(self.H)):
                StubBackbone.h = self.H[q]
                ranked, probs, odds = f.route("q", with_odds=True)
                self.assertEqual(ranked[0], CASE["picks"][q], q)
                if q == 0:
                    on_menu = [e for e in self.menu.ids() if e in self.rows]
                    self.assertEqual(sorted(ranked), sorted(on_menu))
                    want = dict(zip(CASE["entries"], CASE["odds_first_row"], strict=False))
                    self.assertEqual(odds, [want[e] for e in ranked])

    def test_rows_off_the_menu_are_dropped_and_rows_follow_the_menu_order(self):
        with serving(self.head, self.menu_path) as f:
            self.assertEqual(f.models, [e for e in self.menu.ids() if e in self.rows])
            self.assertTrue(any(r not in self.menu.ids() for r in self.rows))
            costs = self.menu.pick_costs()
            self.assertEqual(list(f.mean_cost), [float(costs[e]) for e in f.models])

    def test_entries_without_rows_are_never_routed_to(self):
        head, menu_path, H, rows = write_case(self.tmp.name, MISSING)
        with serving(head, menu_path, env={"FUGAL_LAMBDA": "0.3333333333333333"}) as f:
            self.assertLess(len(f.models), len(menu_v4.parse(menu_path.read_bytes()).ids()))
            for q in range(0, len(H), 3):
                StubBackbone.h = H[q]
                self.assertIn(f.route("q")[0][0], rows)

    def test_the_call_is_the_menu_entrys_request(self):
        with serving(self.head, self.menu_path) as f:
            StubBackbone.h = self.H[0]
            want = next(m for m in V.CASES["menus"] if m["name"] == CASE["case"][0])["requests"]
            for e in f.models:
                self.assertEqual(f.worker_request(e), want[e])
            e = CASE["picks"][0]
            self.assertEqual(f.worker_request(e, 100)["max_tokens"], 100)
            self.assertEqual(f.worker_request(e, 10 ** 9), want[e])
            with mock.patch.object(router, "or_call", return_value=("ok", {"prompt_tokens": 10,
                                                                          "completion_tokens": 20})) as w:
                _, meta = f.answer("what is 15% of 240?", temperature=0.7)
            kw = w.call_args.kwargs
            self.assertEqual(kw["request"], want[e])
            self.assertIsNone(kw["temperature"])
            self.assertEqual(kw["system"], router.WORKER_SYSTEM_PROMPT)
            self.assertEqual(kw["timeout"], router.subnet_menu.call_deadline_s(want[e], 180))
            self.assertEqual((meta["final_model"], meta["worker_model"], meta["protocol"]),
                             (e, want[e]["model"], 4))
            entry = self.menu.entry(e)
            self.assertAlmostEqual(meta["cost"], (10 * entry.price_in + 20 * entry.price_out) / 1e12)

    def test_identity_names_the_menu(self):
        with serving(self.head, self.menu_path) as f:
            ident = f.identity
        self.assertEqual((ident["source"], ident["protocol"], ident["menu_hash"], ident["menu_epoch"],
                          ident["scores_are_odds"]),
                         ("subnet", 4, self.menu.hash, self.menu.epoch_id, True))

    def test_the_route_endpoint(self):
        import test_server as T
        with serving(self.head, self.menu_path) as f:
            StubBackbone.h = self.H[1]
            j = T.client(f).post("/v1/route", json=T.CHAT).json()
        self.assertEqual((j["protocol"], j["worker"]), (4, CASE["picks"][1]))
        self.assertTrue(j["scores_are_odds"])

    def test_a_v4_head_without_its_menu_is_refused(self):
        with self.assertRaises(SystemExit) as cm, serving(self.head):
            pass
        self.assertIn("FUGAL_MENU", str(cm.exception))

    def test_a_menu_that_is_not_one_is_refused(self):
        bad = Path(self.tmp.name, "bad.json")
        bad.write_bytes(self.menu_path.read_bytes() + b"\n")
        with self.assertRaises(SystemExit), serving(self.head, bad):
            pass

    def test_a_head_with_no_row_on_the_menu_is_refused(self):
        z = c.load_v4(self.head.read_bytes())
        z = dict(z, models=np.asarray([f"lab/x{i}@low" for i in range(len(z["models"]))]))
        other = Path(self.tmp.name, "other.npz")
        other.write_bytes(V.B.head_npz(list(z["models"]), z["W"], z["b"]))
        with self.assertRaises(SystemExit), serving(other, self.menu_path):
            pass


class ThroughThePointer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        head, menu_path, self.H, _ = write_case(self.tmp.name, CASE)
        self.sha = c.file_hash(head)
        self.menu = menu_v4.parse(menu_path.read_bytes())
        head.rename(d / f"{self.sha}.npz")
        (d / "menus").mkdir()
        menu_path.rename(d / "menus" / f"{self.menu.hash}.json")
        self.pointer = d / "current.json"
        self.pointer.write_text(json.dumps({
            "version": 1, "head": f"{self.sha}.npz", "head_sha256": self.sha, "protocol": 4,
            "menu": f"menus/{self.menu.hash}.json", "menu_hash": self.menu.hash}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_serves_the_head_and_menu_the_pointer_names(self):
        with serving("unused", pointer=self.pointer) as f:
            StubBackbone.h = self.H[2]
            self.assertEqual(f.route("q")[0][0], CASE["picks"][2])
            self.assertEqual(f.identity["head_sha256"], self.sha)

    def test_a_pointer_to_other_bytes_or_a_bad_pointer_stops_the_server(self):
        Path(self.tmp.name, f"{self.sha}.npz").write_bytes(b"not the head")
        with self.assertRaises(SystemExit), serving("unused", pointer=self.pointer):
            pass
        for bad in ({"version": 1, "head": "../x.npz", "head_sha256": self.sha},
                    {"version": 2, "head": f"{self.sha}.npz", "head_sha256": self.sha},
                    {"version": 1, "head": f"{self.sha}.npz", "head_sha256": self.sha,
                     "protocol": 4, "menu": "../m.json", "menu_hash": self.menu.hash}):
            self.pointer.write_text(json.dumps(bad))
            with self.subTest(bad), self.assertRaises(subnet.ParityError):
                subnet.read_pointer(self.pointer)


class V3Unchanged(unittest.TestCase):
    def test_a_v3_head_without_a_menu_serves_exactly_as_before(self):
        import test_v3_heads as T3
        with tempfile.TemporaryDirectory() as d:
            path = T3.write_head(d, 3)
            with serving(path) as f:
                self.assertEqual((f.protocol, f.prices_path), (3, router.prices_path_for(str(path))))
                self.assertIsNone(f.head.menu)
                StubBackbone.h = T3.unit()
                bare = T3.bare_fugal(f.head, StubBackbone.h)
                self.assertEqual(f.route("q")[0], bare.route("q")[0])
                self.assertEqual(f.worker_request(f.models[0]), bare.worker_request(f.models[0]))


if __name__ == "__main__":
    unittest.main()
