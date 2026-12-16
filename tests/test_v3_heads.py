# Fugal — Apache-2.0. See NOTICE.
"""Serving a head trained on the Fugal subnet (protocol v2 and v3).

    python -m unittest discover -s tests -v

No network, no API key, no backbone. The product must agree with the subnet on three
things, or the odds the subnet scored describe a different call than the one we make:
which menu a head's rows belong to, the exact request fields sent for an entry, and the
odds themselves. Where a subnet checkout is available (FUGAL_SUBNET_DIR, default
~/fugal-subnet), the vendored files and functions are also compared with the
subnet's own at the vendored commit; otherwise those checks are skipped.
"""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from fugal import head_odds, router, subnet, subnet_menu
from fugal import success_contract as c

REPO = Path(__file__).resolve().parents[1]
SOURCE = json.loads((REPO / "data/subnet/SOURCE.json").read_text())
SUBNET_DIR = Path(os.environ.get("FUGAL_SUBNET_DIR", Path.home() / "fugal-subnet"))


def subnet_file(path):
    """A file from the subnet at the vendored commit, or None if no checkout has it."""
    try:
        return subprocess.run(["git", "-C", str(SUBNET_DIR), "show", f"{SOURCE['commit']}:{path}"],
                              capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def subnet_module(path, name):
    """Import one subnet module from the vendored commit, with its success-contract import
    satisfied by our own copy (the same bytes; tests/test_success_contract.py)."""
    src = subnet_file(path)
    if src is None:
        return None
    pkg = types.ModuleType("fugal_subnet")
    vendor = types.ModuleType("fugal_subnet.vendor")
    vendor.success_contract = c
    pkg.vendor = vendor
    with mock.patch.dict(sys.modules, {"fugal_subnet": pkg, "fugal_subnet.vendor": vendor,
                                       "fugal_subnet.vendor.success_contract": c}):
        mod = types.ModuleType(name)
        mod.__file__ = str(SUBNET_DIR / path)
        exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def write_head(tmp, version, W=None, b=None, lam=1.0, entries=None):
    manifest = subnet_menu.load_manifest(version)
    entries = entries or [r["id"] for r in manifest["models"]]
    rng = np.random.default_rng(7)
    W = rng.normal(0, 0.05, (len(entries), 1024)) if W is None else W
    b = rng.normal(0, 0.5, len(entries)) if b is None else b
    z = c.make_head(W, b, entries, manifest, "test-only", lam=lam)
    buf = io.BytesIO()
    np.savez(buf, **z)
    path = Path(tmp) / f"head_v{version}.npz"
    path.write_bytes(buf.getvalue())
    return path


def unit(seed=3):
    h = np.random.default_rng(seed).normal(size=1024).astype(np.float32)
    return h / np.linalg.norm(h)


def bare_fugal(head, hidden):
    """A Fugal with this head and a stub backbone, built the way __init__ builds it."""
    f = router.Fugal.__new__(router.Fugal)
    f.head = head
    f.models, f.W, f.b, f.mean_cost, f.lam = head[:5]
    f.head_context, f.head_format, f.protocol = head.context, head.fmt, head.protocol
    f.scores_are_odds = (head.protocol or 0) >= 3   # router.scores_are_odds for a v3 head
    f.prices, f.max_out_tokens = subnet.serving_price_table(head.protocol), {}
    f.menu = subnet_menu.load_menu(head.protocol)
    f._rlock = threading.Lock()
    out = mock.Mock()
    out.float.return_value.cpu.return_value.numpy.return_value = hidden
    f.router = mock.Mock()
    f.router.hidden.return_value = out
    return f


class TestVendoredFromTheSubnet(unittest.TestCase):
    def test_vendored_files_match_their_pinned_hashes(self):
        for name, item in SOURCE["files"].items():
            with self.subTest(name):
                self.assertEqual(subnet_menu.file_sha256(REPO / "data/subnet" / name), item["sha256"])
        self.assertEqual(subnet_menu.file_sha256(REPO / SOURCE["head_odds"]["vendored"]),
                         SOURCE["head_odds"]["sha256"])

    def test_the_house_prompt_is_the_subnets_v3_prompt(self):
        self.assertEqual(router.WORKER_SYSTEM_PROMPT, subnet_menu.SYSTEM_PROMPT_V3)
        self.assertEqual(hashlib.sha256(router.WORKER_SYSTEM_PROMPT.encode()).hexdigest(),
                         SOURCE["system_prompt_v3"]["sha256"])
        self.assertNotIn("Lead with the answer", router.WORKER_SYSTEM_PROMPT)

    def test_vendored_files_are_the_subnets_bytes(self):
        if subnet_file("fugal_subnet/head_odds.py") is None:
            self.skipTest("no subnet checkout at the vendored commit")
        for name, item in SOURCE["files"].items():
            with self.subTest(name):
                self.assertEqual(subnet_file(item["from"]), (REPO / "data/subnet" / name).read_bytes())
        self.assertEqual(subnet_file(SOURCE["head_odds"]["from"]),
                         (REPO / SOURCE["head_odds"]["vendored"]).read_bytes())
        config = subnet_file("fugal_subnet/config.py").decode()
        self.assertIn(json.dumps(subnet_menu.SYSTEM_PROMPT_V3)[1:60], config.replace('"\n    "', ""))

    def test_request_for_matches_the_subnet_for_every_entry(self):
        rp = subnet_module("fugal_subnet/routing_protocol.py", "routing_protocol")
        if rp is None:
            self.skipTest("no subnet checkout at the vendored commit")
        for version in (2, 3):
            rows = subnet_menu.load_menu(version)
            with mock.patch.object(rp, "_table", lambda v, menu=None, rows=rows: rows):
                for r in rows:
                    with self.subTest(version=version, entry=r["id"]):
                        self.assertEqual(subnet_menu.request_for(version, r["id"], 16384),
                                         rp.request_for(version, r["id"], 16384))

    def test_odds_match_the_subnets_and_the_float_predictions(self):
        W = np.random.default_rng(1).normal(0, 0.1, (6, 1024))
        b = np.array([-6.0, -1.0, 0.0, 0.3, 2.0, 8.0])
        rows = [unit(s) for s in range(5)]
        ours = [[head_odds.odds(W[i], b[i], h) for i in range(6)] for h in rows]
        for h, got in zip(rows, ours, strict=True):
            p = c.predictions(W, b, h)
            self.assertTrue(np.all(np.abs(np.round(p * head_odds.ODDS_SCALE) - got) <= 1))
        sub = subnet_module("fugal_subnet/head_odds.py", "head_odds")
        if sub is None:
            self.skipTest("no subnet checkout at the vendored commit")
        self.assertEqual(ours, [[sub.odds(W[i], b[i], h) for i in range(6)] for h in rows])


class TestHeadProtocol(unittest.TestCase):
    def test_a_v3_head_is_recognised_and_priced_from_the_subnet_menu(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            head = router.load_head(write_head(d, 3), subnet.serving_price_table(3))
        self.assertEqual(head.protocol, 3)
        self.assertEqual(head.fmt, c.CONTRACT)
        self.assertEqual(len(head.models), 53)
        self.assertIn("openai/gpt-6.1-sol@high", head.models)
        menu = {r["id"]: r for r in subnet_menu.load_menu(3)}
        man = {r["id"]: r for r in subnet_menu.load_manifest(3)["models"]}
        i = head.models.index("openai/gpt-6.1-sol@high")
        want = (man["openai/gpt-6.1-sol@high"]["mean_in_tokens"] * menu["openai/gpt-6.1-sol@high"]["in"]
                + man["openai/gpt-6.1-sol@high"]["mean_out_tokens"] * menu["openai/gpt-6.1-sol@high"]["out"]) / 1e6
        self.assertAlmostEqual(float(head.mean_cost[i]), want, places=12)

    def test_a_v2_subnet_head_is_recognised(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            head = router.load_head(write_head(d, 2), subnet.price_table(2))
        self.assertEqual(head.protocol, 2)

    def test_a_success_head_from_another_manifest_is_not_a_subnet_head(self):
        manifest = {"version": "fugal-token-statistics-v1", "profile_id": c.PROFILE_ID,
                    "status": "synthetic-test-only", "sources": ["fixture"], "worker_profile": "mock",
                    "models": [{"id": "a/b", "samples": 2, "mean_in_tokens": 1., "mean_out_tokens": 1.}]}
        z = c.make_head(np.zeros((1, 1024)), np.zeros(1), ["a/b"], manifest, "test-only")
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            p = Path(d) / "h.npz"
            buf = io.BytesIO()
            np.savez(buf, **z)
            p.write_bytes(buf.getvalue())
            head = router.load_head(p, {"a/b": (1e-6, 1e-6)})
        self.assertIsNone(head.protocol)


class TestServingAV3Head(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.head = router.load_head(write_head(self.tmp.name, 3), subnet.serving_price_table(3))
        self.h = unit()
        self.f = bare_fugal(self.head, self.h)

    def tearDown(self):
        self.tmp.cleanup()

    def test_worker_request_is_the_pinned_request_with_a_caller_cap(self):
        e = "anthropic/claude-fable-5.2@max"
        pinned = subnet_menu.request_for(3, e, 16384)
        self.assertEqual(self.f.worker_request(e), pinned)
        self.assertEqual(pinned["provider"]["allow_fallbacks"], False)
        self.assertEqual(self.f.worker_request(e, 1000)["max_tokens"], 1000)
        self.assertEqual(self.f.worker_request(e, 10 ** 9)["max_tokens"], pinned["max_tokens"])
        self.assertEqual(self.f.worker_request(e, "junk"), pinned)
        self.assertEqual(self.f.worker_timeout(pinned), 1800.0)

    def test_routing_picks_what_the_shared_selector_picks(self):
        ranked, probs, odds = self.f.route("what is 15% of 240?", with_odds=True)
        p = c.predictions(self.head.W, self.head.b, self.h)
        order = c.rank(p, self.head.mean_cost, self.head.lam)
        self.assertEqual(ranked, [self.head.models[i] for i in order])
        i = self.head.models.index(ranked[0])
        self.assertEqual(odds[0], head_odds.odds(self.head.W[i], self.head.b[i], self.h))

    def test_answer_sends_the_pinned_request_and_reports_the_odds(self):
        with mock.patch.object(router, "or_call", return_value=("ok", {})) as worker:
            _, meta = self.f.answer("what is 15% of 240?")
        entry = meta["final_model"]
        req = subnet_menu.request_for(3, entry, 16384)
        self.assertEqual(worker.call_args.kwargs["request"], req)
        self.assertEqual(worker.call_args.kwargs["timeout"], subnet_menu.call_deadline_s(req, 180))
        self.assertEqual(worker.call_args.kwargs["system"], router.WORKER_SYSTEM_PROMPT)
        self.assertEqual(meta["worker_model"], req["model"])
        self.assertTrue(meta["scores_are_odds"])
        self.assertEqual(meta["protocol"], 3)
        i = self.head.models.index(entry)
        self.assertEqual(meta["odds"], head_odds.odds(self.head.W[i], self.head.b[i], self.h) / 10000)

    def test_or_request_sends_the_request_fields_verbatim(self):
        req = subnet_menu.request_for(3, "openai/gpt-6.1-sol@high", 16384)
        resp = mock.Mock(status_code=200)
        resp.json.return_value = {"choices": [{"message": {"content": "x"}}], "usage": {}}
        with mock.patch("httpx.post", return_value=resp) as post:
            router.or_request("openai/gpt-6.1-sol@high", [{"role": "user", "content": "q"}],
                              request=req, timeout=1800)
        sent = post.call_args.kwargs["json"]
        self.assertEqual({k: sent[k] for k in req}, req)
        self.assertEqual(sent["model"], "openai/gpt-6.1-sol")
        self.assertEqual(post.call_args.kwargs["timeout"], 1800)

    def test_the_stream_sends_the_same_request(self):
        sys.path.insert(0, str(Path(__file__).parent))
        import test_server as T
        up = T.fake_upstream()
        with mock.patch.dict(os.environ, {"FUGAL_API_KEY": "sk-or-test"}), \
                mock.patch.object(T.S, "worker_stream", up):
            r = T.client(self.f).post("/v1/chat/completions", json={**T.CHAT, "stream": True})
        self.assertEqual(r.status_code, 200, r.text)
        p = up.payloads[0]
        entry = json.loads(T.sse_events(r.text)[0][1])["fugal"]["model"]
        req = subnet_menu.request_for(3, entry, 16384)
        self.assertEqual({k: p[k] for k in req}, req)
        self.assertEqual(p["messages"][0], {"role": "system", "content": router.WORKER_SYSTEM_PROMPT})
        first = json.loads(T.sse_events(r.text)[0][1])["fugal"]
        self.assertTrue(first["scores_are_odds"])
        self.assertEqual(first["worker_model"], req["model"])

    def test_the_route_endpoint_reports_odds(self):
        sys.path.insert(0, str(Path(__file__).parent))
        import test_server as T
        j = T.client(self.f).post("/v1/route", json=T.CHAT).json()
        self.assertTrue(j["scores_are_odds"])
        self.assertEqual(j["protocol"], 3)
        self.assertEqual(len(j["ranked"]), 53)
        self.assertTrue(all(0 <= r["odds"] <= 1 for r in j["ranked"]))


MENU_B_ADDED = ["openai/gpt-6.2-astra@high", "openai/gpt-6.2-astra@low", "openai/gpt-6.2-astra@max",
                "openai/gpt-6.2-sol@high", "openai/gpt-6.2-sol@low", "openai/gpt-6.2-sol@max",
                "openai/gpt-6.2-sol@medium"]
HEADS_DIR = Path(os.environ.get("FUGAL_TEST_V3_HEADS",
                                Path.home() / "fugal-deploy/heads-2026-11-17"))


def write_menu_b_head(tmp, seed=11):
    """A synthetic head fit against menu B's token manifest (60 entries)."""
    with open(REPO / "data/subnet/benchmark_tokens_v3b.json") as f:
        manifest = json.load(f)
    entries = [r["id"] for r in manifest["models"]]
    rng = np.random.default_rng(seed)
    z = c.make_head(rng.normal(0, 0.05, (len(entries), 1024)), rng.normal(0, 0.5, len(entries)),
                    entries, manifest, "test-only", lam=1.0)
    buf = io.BytesIO()
    np.savez(buf, **z)
    path = Path(tmp) / "head_v3b.npz"
    path.write_bytes(buf.getvalue())
    return path


class TestMenuB(unittest.TestCase):
    """fugal-subnet v0.6.0: menu B = menu A's 53 entries + 7 GPT-6.2 entries, from finney
    block 9,531,000. A 60-entry head is protocol 3; a 53-entry head is unchanged."""

    def test_menu_b_is_menu_a_plus_the_seven_entries_row_for_row(self):
        a = {r["id"]: r for r in json.loads((REPO / "data/subnet/models_v3.json").read_text())}
        b = {r["id"]: r for r in json.loads((REPO / "data/subnet/models_v3b.json").read_text())}
        self.assertEqual(sorted(set(b) - set(a)), MENU_B_ADDED)
        self.assertEqual({k: b[k] for k in a}, a)       # menu A's rows unchanged in menu B

    def test_both_v3_menus_are_protocol_3(self):
        with tempfile.TemporaryDirectory() as d:
            for path, n in ((write_head(d, 3), 53), (write_menu_b_head(d), 60)):
                with self.subTest(n=n):
                    self.assertEqual(subnet.protocol_of_path(str(path)), 3)
                    self.assertEqual(router.prices_path_for(str(path)),
                                     str(REPO / "data/subnet/models_v3b.json"))
                    head = router.load_head(str(path), subnet.serving_price_table(3))
                    self.assertEqual((head.protocol, len(head.models)), (3, n))

    def test_menu_b_entries_get_their_pinned_request(self):
        with tempfile.TemporaryDirectory() as d:
            f = bare_fugal(router.load_head(str(write_menu_b_head(d)),
                                            subnet.serving_price_table(3)), unit())
        for entry in MENU_B_ADDED:
            with self.subTest(entry):
                req = f.worker_request(entry)
                self.assertEqual(req["model"], entry.split("@")[0])
                self.assertEqual(req["reasoning"], {"effort": entry.split("@")[1]})
                self.assertIs(req["provider"]["allow_fallbacks"], False)

    def test_request_for_matches_the_subnet_on_menu_b(self):
        rp = subnet_module("fugal_subnet/routing_protocol.py", "routing_protocol")
        if rp is None:
            self.skipTest("no subnet checkout at the vendored commit")
        for r in subnet_menu.load_menu(3):
            with self.subTest(entry=r["id"]):
                self.assertEqual(subnet_menu.request_for(3, r["id"], 16384),
                                 rp.request_for(3, r["id"], 16384, menu="b"))

    def test_a_v3_call_sends_no_temperature(self):
        with tempfile.TemporaryDirectory() as d:
            f = bare_fugal(router.load_head(str(write_head(d, 3)),
                                            subnet.serving_price_table(3)), unit())
        self.assertIsNone(f.worker_temperature(0.7))
        with mock.patch.object(router, "or_call", return_value=("x", {})) as worker:
            f.answer("q", temperature=0.7)
        self.assertIsNone(worker.call_args.kwargs["temperature"])
        legacy = router.Fugal.__new__(router.Fugal)
        self.assertEqual(legacy.worker_temperature(0.7), 0.7)   # v1/v2/legacy: unchanged


class TestPickParityWithRealHeads(unittest.TestCase):
    """For real v3 miner heads (FUGAL_TEST_V3_HEADS, not shipped): core's serving costs equal
    the subnet's benchmark costs, and core's pick equals the subnet harness's pick
    (_route_question: rank(predictions, benchmark_costs_for(head, 3), lambda=1.0)[0]) on
    fixed inputs, on both menus."""

    def setUp(self):
        self.heads = sorted(HEADS_DIR.glob("*.npz")) if HEADS_DIR.is_dir() else []
        self.rp = subnet_module("fugal_subnet/routing_protocol.py", "routing_protocol")
        if not self.heads or self.rp is None:
            self.skipTest("real v3 heads or the subnet checkout not present locally")

    def test_costs_and_picks_equal_the_subnets(self):
        H = np.stack([unit(s) for s in range(256)])
        for path in self.heads:
            with self.subTest(path.name):
                z = c.validate_head(c.read_archive(path.read_bytes()))
                head = router.load_head(str(path), subnet.serving_price_table(3))
                self.assertEqual(head.protocol, 3)
                self.assertEqual(head.lam, 1.0)
                for menu in ("a", "b"):
                    theirs = self.rp.benchmark_costs_for(types.SimpleNamespace(success=z), 3,
                                                         menu=menu)
                    np.testing.assert_array_equal(np.asarray(head.mean_cost), theirs)
                    p = c.predictions(z["W"], z["b"], H)
                    subnet_pick = c.rank(p, theirs, 1.0)[:, 0]
                    f = bare_fugal(head, H[0])
                    for i in range(len(H)):
                        f.router.hidden.return_value.float.return_value.cpu.return_value \
                            .numpy.return_value = H[i]
                        self.assertEqual(f.route("q")[0][0], head.models[int(subnet_pick[i])])


if __name__ == "__main__":
    unittest.main()
