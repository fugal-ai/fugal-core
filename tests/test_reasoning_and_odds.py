"""The product calls each model with the reasoning setting the subnet scored it under, and
says whether the serving head's numbers are chances.

Two gaps closed here:
- the subnet pins ONE OpenRouter `reasoning` object per model (data/subnet/models_v{N}.json)
  and scores heads on answers produced under it; the product used to omit it, so it served
  a different worker than the one the head was scored on;
- a subnet head that won on picks (protocols 1-2) orders the models but was never held to
  its numbers being chances; the site reads `scores_are_odds` to decide whether to print
  "N% chance it's right", and the server never sent it.
No network and no spend: every worker call is mocked.
"""
import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests"))

from fugal import router, subnet  # noqa: E402
from fugal import success_contract as c  # noqa: E402
from test_subnet_head import JULY, NEEDS_SHIPPED_HEAD, clean_env, make_subnet_head, npz_bytes  # noqa: E402

V2_SHEET = subnet.price_table_path(2)


class PinnedReasoning(unittest.TestCase):
    def test_subnet_sheet_pins_one_object_per_model_and_legacy_sheet_none(self):
        with open(V2_SHEET) as f:
            rows = json.load(f)
        got = router.load_reasoning(V2_SHEET)
        self.assertEqual(got, {r["id"]: r["reasoning"] for r in rows})
        self.assertEqual(len(got), len(rows))
        self.assertEqual(router.load_reasoning(router.PRICES), {})

    def test_effort_and_enabled_pass_through_without_touching_the_budget(self):
        table = {"o/m": {"effort": "medium"}, "d/m": {"enabled": True}}
        self.assertEqual(router.worker_settings("o/m", table, 4096), ({"effort": "medium"}, 4096))
        self.assertEqual(router.worker_settings("d/m", table, 777), ({"enabled": True}, 777))

    def test_a_token_budget_gets_room_for_an_answer(self):
        table = {"a/m": {"max_tokens": 8192}}
        r, mt = router.worker_settings("a/m", table, 4096)
        self.assertEqual(r, {"max_tokens": 8192})
        self.assertEqual(mt, 8192 + router.DEFAULT_MAX_TOKENS)
        # A caller asking for more keeps it; the model's ceiling still wins.
        self.assertEqual(router.worker_settings("a/m", table, 20000)[1], 20000)
        self.assertEqual(router.worker_settings("a/m", table, 4096, model_max=10000),
                         ({"max_tokens": 8192}, 10000))
        # A ceiling that cannot hold the budget drops the setting rather than send a
        # request the provider refuses.
        self.assertEqual(router.worker_settings("a/m", table, 4096, model_max=8192),
                         (None, 8192))

    def test_unpinned_model_changes_nothing(self):
        self.assertEqual(router.worker_settings("x/y", {}, 4096), (None, 4096))
        self.assertEqual(router.worker_settings("x/y", None, 4096), (None, 4096))

    def test_the_returned_object_is_a_copy(self):
        table = {"o/m": {"effort": "low"}}
        r, _ = router.worker_settings("o/m", table, 4096)
        r["effort"] = "high"
        self.assertEqual(table["o/m"], {"effort": "low"})

    def test_or_request_sends_the_object_verbatim(self):
        resp = mock.Mock(status_code=200)
        resp.json.return_value = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
        with mock.patch("httpx.post", return_value=resp) as post:
            router.or_request("o/m", [{"role": "user", "content": "hi"}],
                              reasoning={"effort": "medium"})
            self.assertEqual(post.call_args.kwargs["json"]["reasoning"], {"effort": "medium"})
            router.or_request("o/m", [{"role": "user", "content": "hi"}])
            self.assertNotIn("reasoning", post.call_args.kwargs["json"])

    def _fugal(self, reasoning, model="first"):
        f = router.Fugal.__new__(router.Fugal)
        f.head_format, f.head_context = c.CONTRACT, "standalone"
        f.models, f.W, f.b = [model, "second"], np.zeros((2, 1024)), np.zeros(2)
        f.mean_cost, f.lam = np.array([.001, .002]), 1
        f.max_out_tokens, f.prices = {}, {model: (1e-6, 2e-6)}
        f.reasoning = reasoning
        f._rlock = threading.Lock()
        hidden = mock.Mock()
        hidden.float.return_value.cpu.return_value.numpy.return_value = np.zeros(1024)
        f.router = mock.Mock()
        f.router.hidden.return_value = hidden
        return f

    def test_answer_calls_the_worker_with_its_pinned_setting(self):
        f = self._fugal({"first": {"max_tokens": 8192}})
        with mock.patch.object(router, "or_call", return_value=("answer", {})) as worker:
            f.answer("what is 2+2?")
        sent = worker.call_args.kwargs["request"]      # the worker's request fields, as sent
        self.assertEqual(sent["reasoning"], {"max_tokens": 8192})
        self.assertEqual(sent["max_tokens"], 8192 + router.DEFAULT_MAX_TOKENS)

    def test_tool_turn_calls_the_worker_with_its_pinned_setting(self):
        f = self._fugal({"first": {"effort": "medium"}})
        with mock.patch.object(router, "or_request", return_value=({"content": "x"}, {})) as w:
            f.answer("q", tools=[{"type": "function", "function": {"name": "t"}}])
        self.assertEqual(w.call_args.kwargs["request"]["reasoning"], {"effort": "medium"})


class ScoresAreOdds(unittest.TestCase):
    def _subnet_head_file(self, d):
        data = npz_bytes(make_subnet_head(2))
        p = os.path.join(d, hashlib.sha256(data).hexdigest() + ".npz")
        with open(p, "wb") as f:
            f.write(data)
        return p, router.load_head(p, subnet.price_table(2))

    @NEEDS_SHIPPED_HEAD
    def test_research_head_is_odds(self):
        with clean_env():
            head = router.load_head(JULY, router.load_prices(router.PRICES)[0])
            self.assertTrue(router.scores_are_odds(JULY, head))
            self.assertTrue(router.head_identity(JULY, head)["scores_are_odds"])

    def test_head_that_won_on_picks_is_not_odds(self):
        with tempfile.TemporaryDirectory() as d, clean_env():
            os.environ.pop("FUGAL_SCORES_ARE_ODDS", None)
            p, head = self._subnet_head_file(d)
            self.assertFalse(router.scores_are_odds(p, head))
            self.assertIs(router.head_identity(p, head)["scores_are_odds"], False)

    def test_odds_scoring_protocol_is_odds(self):
        with tempfile.TemporaryDirectory() as d, clean_env():
            os.environ.pop("FUGAL_SCORES_ARE_ODDS", None)
            p, head = self._subnet_head_file(d)
            with mock.patch.object(subnet, "protocol_of_path", return_value=3):
                self.assertTrue(router.scores_are_odds(p, head))

    def test_operator_override(self):
        with tempfile.TemporaryDirectory() as d, clean_env():
            p, head = self._subnet_head_file(d)
            with mock.patch.dict(os.environ, {"FUGAL_SCORES_ARE_ODDS": "1"}):
                self.assertTrue(router.scores_are_odds(p, head))
            with mock.patch.dict(os.environ, {"FUGAL_SCORES_ARE_ODDS": "0"}):
                self.assertFalse(router.scores_are_odds(JULY, head))


class ServerSendsBoth(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("FUGAL_API_KEY", "sk-or-test")
        import test_server as T
        self.T = T

    def test_route_reports_scores_are_odds(self):
        f2 = self.T.FakeFugal()
        self.assertTrue(self.T.client(f2).post("/v1/route", json={"query": "q"})
                        .json()["scores_are_odds"])
        f2.scores_are_odds = False
        self.assertIs(self.T.client(f2).post("/v1/route", json={"query": "q"})
                      .json()["scores_are_odds"], False)

    def test_stream_payload_carries_the_pinned_setting(self):
        from fugal import serve as S
        f2 = self.T.FakeFugal()
        f2.reasoning = {self.T.CHEAP: {"max_tokens": 2048}}
        up = self.T.fake_upstream()
        with mock.patch.object(S, "worker_stream", up):
            r = self.T.client(f2).post("/v1/chat/completions",
                                       json={**self.T.CHAT, "stream": True})
        self.assertEqual(r.status_code, 200, r.text)
        payload = up.payloads[0]
        self.assertEqual(payload["reasoning"], {"max_tokens": 2048})
        self.assertGreater(payload["max_tokens"], 2048)

    def test_stream_payload_unchanged_without_a_pinned_setting(self):
        from fugal import serve as S
        up = self.T.fake_upstream()
        with mock.patch.object(S, "worker_stream", up):
            self.T.client().post("/v1/chat/completions", json={**self.T.CHAT, "stream": True})
        self.assertNotIn("reasoning", up.payloads[0])


if __name__ == "__main__":
    unittest.main()
