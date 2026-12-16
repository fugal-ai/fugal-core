"""A protocol 5 head's numbers are scores, not odds (fugal/router.py scores_are_odds).

Protocols 3 and 4 decided the subnet's seat on the Brier score of a head's odds, so their
numbers were held to being calibrated chances. Protocol 5 scores real picks only ("Prediction
odds no longer decide anything; they are only how your head picks", fugal-subnet
MINER_GUIDE.md): a v5 head's numbers order the entries and must not be shown as a chance of a
right answer. Picks and their order do not change; only how the numbers are labelled.

No network, no backbone: the v5 heads and menu are tests/fixtures/v5's, the v4 ones
tests/fixtures/v4's, routed through router.Fugal's own __init__ with a stub backbone.
"""
import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import test_server as T  # noqa: E402
import test_v4_serving as S  # noqa: E402
import v5_reveals as R5  # noqa: E402

from fugal import router, serve, subnet, success_contract  # noqa: E402

# Wording that presents a number as a chance of being right.
CHANCE_WORDS = re.compile(r"probab|odds|chance|likel|confiden", re.I)
PERCENT = re.compile(r"\d\s*%")


@contextlib.contextmanager
def v5_served(name="holder"):
    with tempfile.TemporaryDirectory() as d:
        Path(d, "h.npz").write_bytes(R5.HEADS[name][3])
        Path(d, "m.json").write_bytes(R5.MENU.raw)
        with S.serving(Path(d, "h.npz"), Path(d, "m.json"), env={"FUGAL_PROTOCOL": "5"}) as f:
            S.StubBackbone.h = R5.H[3]
            yield f


@contextlib.contextmanager
def v4_served():
    with tempfile.TemporaryDirectory() as d:
        head, menu, H, _ = S.write_case(d, S.CASE)
        with S.serving(head, menu) as f:
            S.StubBackbone.h = H[1]
            yield f


def table(f):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        serve.print_ranking(f, "q")
    return out.getvalue()


class TheFlag(unittest.TestCase):
    def head(self, protocol):
        return router.Head([], None, None, None, 1.0, "standalone", success_contract.CONTRACT,
                           "", "", protocol, None)

    def test_per_protocol(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FUGAL_SCORES_ARE_ODDS", None)
            self.assertTrue(router.scores_are_odds("unused", self.head(4)))
            self.assertFalse(router.scores_are_odds("unused", self.head(5)))
            # A non-menu subnet head: its protocol comes from the file; 3 is odds, 1, 2 and
            # anything this code does not know are not.
            for version, want in ((3, True), (2, False), (1, False), (6, False), (None, False)):
                with self.subTest(version=version), \
                        mock.patch.object(subnet, "protocol_of_path", return_value=version):
                    self.assertIs(router.scores_are_odds("unused", self.head(None)), want)
            os.environ["FUGAL_SCORES_ARE_ODDS"] = "1"            # the operator override still wins
            self.assertTrue(router.scores_are_odds("unused", self.head(5)))

    def test_the_served_heads(self):
        with v5_served() as f:
            self.assertEqual((f.protocol, f.scores_are_odds, f.identity["scores_are_odds"]),
                             (5, False, False))
        with v4_served() as f:
            self.assertEqual((f.protocol, f.scores_are_odds), (4, True))


class Cli(unittest.TestCase):
    def test_a_v5_table_shows_a_score_and_an_order(self):
        with v5_served() as f:
            text = table(f)
            ranked, _ = f.route("q")
        header = text.splitlines()[0]
        self.assertIn("score", header)
        self.assertNotIn("p_solve", text)
        self.assertIsNone(CHANCE_WORDS.search(text.replace("not chances of a right answer", "")),
                          text)
        self.assertIsNone(PERCENT.search(text), text)
        self.assertNotIn("#####", text)                    # no bar
        rows = [ln.split() for ln in text.splitlines()[1:] if ln.strip()[:1].isdigit()]
        self.assertEqual([r[1] for r in rows], ranked)     # the order is the routing order
        self.assertEqual([int(r[0]) for r in rows], list(range(1, len(ranked) + 1)))
        self.assertTrue(rows[0][-1].endswith("WORKER"))

    def test_a_v4_table_is_unchanged(self):
        with v4_served() as f:
            text = table(f)
        self.assertEqual(text.splitlines()[0].split(), ["model", "p_solve", "$/query", "utility"])
        self.assertIn("#", text)

    def test_the_verbose_answer_line(self):
        for served, word in ((v5_served, "score="), (v4_served, "p_solve=")):
            with self.subTest(word), served() as f, \
                    mock.patch.object(router, "or_call", return_value=("ok", {"cost": 0.0})), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                f.answer("q", verbose=True)
            self.assertIn(word, out.getvalue())


class Server(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("FUGAL_API_KEY", "sk-or-test")

    def test_route_endpoint_for_a_v5_head(self):
        with v5_served() as f:
            j = T.client(f).post("/v1/route", json=T.CHAT).json()
            ranked, _ = f.route("q")
        self.assertIs(j["scores_are_odds"], False)
        self.assertEqual([r["model"] for r in j["ranked"]], ranked)     # order unchanged
        self.assertEqual([r["rank"] for r in j["ranked"]], list(range(1, len(ranked) + 1)))
        self.assertTrue(all(r["odds"] is None for r in j["ranked"]))
        self.assertEqual(j["worker"], ranked[0])

    def test_route_endpoint_for_a_v4_head_keeps_its_odds(self):
        with v4_served() as f:
            j = T.client(f).post("/v1/route", json=T.CHAT).json()
        self.assertTrue(j["scores_are_odds"])
        self.assertTrue(all(isinstance(r["odds"], float) for r in j["ranked"]))

    def test_answer_meta_and_the_log_line(self):
        for served, odds_ok, word in ((v5_served, False, "score="), (v4_served, True, "p_solve=")):
            with self.subTest(word), served() as f, \
                    mock.patch.object(router, "or_call", return_value=("ok", {"cost": 0.001})), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                r = T.client(f).post("/v1/chat/completions", json=T.CHAT)
                meta = r.json()["fugal"]
            self.assertIs(meta["scores_are_odds"], odds_ok)
            self.assertEqual(meta["odds"] is not None, odds_ok)
            self.assertIn(word, out.getvalue())

    def test_the_stream_route_event(self):
        with v5_served() as f, mock.patch.object(serve, "worker_stream", T.fake_upstream()), \
                contextlib.redirect_stdout(io.StringIO()):
            r = T.client(f).post("/v1/chat/completions", json={**T.CHAT, "stream": True})
        first = [d for _, d in T.sse_events(r.text) if d and '"stage": "route"' in d][0]
        self.assertIn('"scores_are_odds": false', first)
        self.assertIn('"odds": null', first)

    def test_models_listing_claims_no_odds(self):
        text = T.client().get("/v1/models").text
        self.assertIsNone(CHANCE_WORDS.search(text), text)


if __name__ == "__main__":
    unittest.main()
