"""Subnet heads in core: protocol detection, pinned tables, reveal parity, landing, identity,
gate-C estimators. Synthetic fixtures only; no backbone, no network.

Real miner heads are never copied into the repo. The last class reads them from a local
directory (FUGAL_SUBNET_HEADS) when present and skips otherwise.
"""
import contextlib
import glob
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "verify"))

from fugal import router, subnet  # noqa: E402
from fugal import success_contract as c  # noqa: E402

JULY = os.path.join(REPO, "data", "router_head.npz")
# The public tree ships no trained head; tests that read the legacy shipped head skip without it.
NEEDS_SHIPPED_HEAD = unittest.skipUnless(os.path.exists(JULY),
                                         "the public tree ships no trained head (data/router_head.npz is withheld)")


def make_subnet_head(version=2, models=None, seed=0, lam=1.0, manifest=None):
    manifest = manifest or subnet.manifest(version)
    models = models or [r["id"] for r in manifest["models"]][:4]
    rng = np.random.default_rng(seed)
    return c.make_head(rng.normal(0, 3, (len(models), 1024)), rng.normal(0, .5, len(models)),
                       models, manifest, "synthetic-test-only", lam=lam)


def npz_bytes(z):
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def unit_rows(n, seed=1):
    H = np.random.default_rng(seed).normal(size=(n, 1024))
    return H / np.linalg.norm(H, axis=1, keepdims=True)


def make_reveal(z, head_hash, uid=7, n=40, version=2, seed=1, epoch="e00099999"):
    """A reveal shaped like the validator's: questions in arbitrary order, decisions in the
    global (sorted) model index space, ordered by question id. Returns (reveal, embed)."""
    qids = [f"q{i:04d}" for i in range(n)]
    prompts = {q: f"question {q}?" for q in qids}
    H = unit_rows(n, seed)
    picks = subnet.benchmark_picks(z, H, version)       # aligned with sorted qids
    menu = subnet.menu(version)
    decisions = [menu.index(str(z["models"][i])) for i in picks]
    shuffled = qids[:]
    random.Random(seed).shuffle(shuffled)
    reveal = {"epoch_id": epoch, "protocol_version": version,
              "routing_protocol": subnet.routing_identity(1), "models": menu,
              "environment": {"epoch": {"price_table_v2": c.file_hash(subnet.price_table_path(2))}},
              "questions": [{"question_id": q, "prompt": prompts[q]} for q in shuffled],
              "head_hashes": {str(uid): head_hash}, "routing_decisions": {str(uid): decisions},
              "v2_state": {"owners": {head_hash: "5SyntheticHotkey"}},
              "champion": {"event": "first", "champion": head_hash}}
    by_prompt = {prompts[q]: H[i] for i, q in enumerate(qids)}

    def embed(ps):
        return np.stack([by_prompt[p] for p in ps])
    return reveal, embed


@contextlib.contextmanager
def clean_env():
    with mock.patch.dict(os.environ, {}, clear=False):
        for k in ("FUGAL_PRICES", "FUGAL_LAMBDA", "FUGAL_MODELS"):
            os.environ.pop(k, None)
        yield


class PinnedTables(unittest.TestCase):
    def test_pinned_files_match_source_and_reveal_identity(self):
        for v in subnet.PROTOCOLS:
            subnet.price_table_path(v)                   # sha256 checked
        self.assertEqual(len(subnet.menu(2)), 19)
        self.assertEqual(subnet.menu(2), sorted(subnet.menu(2)))
        # The v1 identity every real reveal carries (mainnet e00026202, testnet e00023397).
        self.assertTrue(subnet.routing_identity(1).startswith("49390166e93fbf5c"))

    def test_tampered_table_is_refused(self):
        src = subnet._source()
        src["files"]["models_v2.json"]["sha256"] = "0" * 64
        with mock.patch.object(subnet, "_source", return_value=src):
            with self.assertRaises(subnet.ParityError):
                subnet.price_table(2)


class ProtocolDetection(unittest.TestCase):
    def test_protocol_from_cost_profile_never_guessed(self):
        self.assertEqual(subnet.protocol_of(make_subnet_head(2)), 2)
        self.assertEqual(subnet.protocol_of(make_subnet_head(1)), 1)
        synthetic = {"version": "fugal-token-statistics-v1", "profile_id": c.PROFILE_ID,
                     "status": "synthetic-test-only", "sources": ["x"], "worker_profile": "mock",
                     "models": [{"id": "a/b", "samples": 1, "mean_in_tokens": 1., "mean_out_tokens": 1.}]}
        with self.assertRaises(subnet.ParityError):
            subnet.protocol_of(make_subnet_head(models=["a/b"], manifest=synthetic))

    def test_unknown_embedding_profile_refused_by_the_serving_loader(self):
        z = make_subnet_head(2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.npz")
            with open(p, "wb") as f:
                f.write(npz_bytes(dict(z, profile_id=np.asarray("f" * 64))))
            with clean_env(), self.assertRaises(ValueError):
                router.load_head(p, subnet.price_table(2))

    def test_default_price_sheet_follows_the_head(self):
        with tempfile.TemporaryDirectory() as d, clean_env():
            for v in (1, 2):
                p = os.path.join(d, f"v{v}.npz")
                with open(p, "wb") as f:
                    f.write(npz_bytes(make_subnet_head(v)))
                self.assertEqual(router.prices_path_for(p), subnet.price_table_path(v))
            self.assertEqual(router.prices_path_for(JULY), router.PRICES)
            os.environ["FUGAL_PRICES"] = "/explicit.json"
            self.assertEqual(router.prices_path_for(os.path.join(d, "v2.npz")), "/explicit.json")

    def test_unknown_protocol_success_head_refused_without_explicit_prices(self):
        synthetic = {"version": "fugal-token-statistics-v1", "profile_id": c.PROFILE_ID,
                     "status": "synthetic-test-only", "sources": ["x"], "worker_profile": "mock",
                     "models": [{"id": "a/b", "samples": 1, "mean_in_tokens": 1., "mean_out_tokens": 1.}]}
        with tempfile.TemporaryDirectory() as d, clean_env():
            p = os.path.join(d, "h.npz")
            with open(p, "wb") as f:
                f.write(npz_bytes(make_subnet_head(models=["a/b"], manifest=synthetic)))
            with self.assertRaises(SystemExit):
                router.prices_path_for(p)


@NEEDS_SHIPPED_HEAD
class JulyHeadUnchanged(unittest.TestCase):
    def test_july_head_loads_exactly_as_before(self):
        z = np.load(JULY, allow_pickle=False)
        with clean_env():
            head = router.load_head(JULY, router.load_prices(router.prices_path_for(JULY))[0])
        self.assertEqual(head.fmt, "v1")
        self.assertEqual(head.models, [str(m) for m in z["models"]])
        np.testing.assert_array_equal(head.mean_cost, z["mean_cost"])
        np.testing.assert_array_equal(head.W, z["W"])
        self.assertIsNone(subnet.protocol_of_path(JULY))


class RevealParity(unittest.TestCase):
    def setUp(self):
        self.z = make_subnet_head(2)
        self.data = npz_bytes(self.z)
        self.hash = hashlib.sha256(self.data).hexdigest()
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "head.npz")
        with open(self.path, "wb") as f:
            f.write(self.data)

    def tearDown(self):
        self.tmp.cleanup()

    def test_serving_path_reproduces_recorded_decisions(self):
        reveal, embed = make_reveal(self.z, self.hash)
        with clean_env():
            results, problems, h, v = subnet.run_parity(self.path, [("r", reveal)], embed)
        self.assertEqual((problems, h, v), ([], self.hash, 2))
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].ok, results[0].mismatches)

    def test_operator_overrides_do_not_leak_into_parity(self):
        reveal, embed = make_reveal(self.z, self.hash)
        with mock.patch.dict(os.environ, {"FUGAL_LAMBDA": "50", "FUGAL_MODELS": str(self.z["models"][0])}):
            results, problems, _, _ = subnet.run_parity(self.path, [("r", reveal)], embed)
            self.assertEqual(os.environ["FUGAL_LAMBDA"], "50")      # restored afterwards
        self.assertTrue(results[0].ok and not problems)

    def test_a_changed_decision_is_reported(self):
        reveal, embed = make_reveal(self.z, self.hash)
        d = reveal["routing_decisions"]["7"]
        d[3] = (d[3] + 1) % len(reveal["models"])
        with clean_env():
            results, _, _, _ = subnet.run_parity(self.path, [("r", reveal)], embed)
        self.assertEqual(len(results[0].mismatches), 1)
        self.assertFalse(results[0].ok)

    def test_question_order_is_by_id_not_by_list_position(self):
        reveal, embed = make_reveal(self.z, self.hash)
        qids, _ = subnet.scored_questions(reveal)
        self.assertEqual(qids, sorted(qids))
        self.assertNotEqual([q["question_id"] for q in reveal["questions"]], qids)

    def test_reveal_from_other_tables_or_protocol_is_refused(self):
        reveal, embed = make_reveal(self.z, self.hash)
        bad = dict(reveal, environment={"epoch": {"price_table_v2": "0" * 64}})
        with clean_env():
            _, problems, _, _ = subnet.run_parity(self.path, [("r", bad)], embed)
        self.assertTrue(problems)
        z1 = make_subnet_head(1)
        b1 = npz_bytes(z1)
        r1, e1 = make_reveal(z1, hashlib.sha256(b1).hexdigest(), version=1)
        r1["head_hashes"]["7"] = self.hash                  # v1 reveal naming a v2 head
        with clean_env():
            results, problems, _, _ = subnet.run_parity(self.path, [("r1", r1)], e1)
        self.assertFalse(results)
        self.assertTrue(any("protocol" in p for p in problems))

    def test_lambda_other_than_one_is_a_problem(self):
        z = make_subnet_head(2, lam=2.0)
        with open(self.path, "wb") as f:
            f.write(npz_bytes(z))
        h = hashlib.sha256(npz_bytes(z)).hexdigest()
        reveal, embed = make_reveal(z, h)
        with clean_env():
            _, problems, _, _ = subnet.run_parity(self.path, [("r", reveal)], embed)
        self.assertTrue(any("lam" in p for p in problems))


@NEEDS_SHIPPED_HEAD
class LandHead(unittest.TestCase):
    def setUp(self):
        import land_head
        self.land_head = land_head
        self.z = make_subnet_head(2, seed=3)
        self.data = npz_bytes(self.z)
        self.hash = hashlib.sha256(self.data).hexdigest()
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.head = os.path.join(d, "candidate.npz")
        with open(self.head, "wb") as f:
            f.write(self.data)
        reveal, self.embed = make_reveal(self.z, self.hash, uid=12)
        self.reveal = os.path.join(d, "reveal.json")
        with open(self.reveal, "w", encoding="utf-8") as f:
            json.dump(reveal, f)
        self.out = os.path.join(d, "heads")
        with open(JULY, "rb") as f:
            self.july_before = hashlib.sha256(f.read()).hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra, sha=None):
        argv = [self.head, "--sha256", sha or self.hash, "--reveal", self.reveal,
                "--out-dir", self.out, "--cache", "", *extra]
        with clean_env(), contextlib.redirect_stdout(io.StringIO()) as out:
            code = self.land_head.main(argv, embed=self.embed)
        return code, out.getvalue()

    def test_lands_with_provenance_and_never_touches_the_shipped_head(self):
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        rec = json.load(open(os.path.join(self.out, self.hash + ".landed.json"), encoding="utf-8"))
        self.assertEqual((rec["epoch"], rec["uid"], rec["hotkey"], rec["netuid"], rec["protocol"]),
                         ("e00099999", 12, "5SyntheticHotkey", 70, 2))
        self.assertEqual(rec["parity"][0]["equal"], rec["parity"][0]["questions"])
        with open(os.path.join(self.out, self.hash + ".npz"), "rb") as f:
            self.assertEqual(f.read(), self.data)
        with open(JULY, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), self.july_before)

    def test_hash_mismatch_refused_and_nothing_written(self):
        code, out = self.run_main(sha="0" * 64)
        self.assertEqual(code, 2)
        self.assertIn("sha256 mismatch", out)
        self.assertFalse(os.path.exists(self.out))

    def test_parity_failure_refused(self):
        reveal = json.load(open(self.reveal, encoding="utf-8"))
        d = reveal["routing_decisions"]["12"]
        d[0] = (d[0] + 1) % len(reveal["models"])
        with open(self.reveal, "w", encoding="utf-8") as f:
            json.dump(reveal, f)
        code, out = self.run_main()
        self.assertEqual(code, 2)
        self.assertIn("parity FAILED", out)
        self.assertFalse(os.path.exists(self.out))

    def test_no_scoring_reveal_refused(self):
        reveal = json.load(open(self.reveal, encoding="utf-8"))
        reveal["head_hashes"] = {"12": "f" * 64}
        with open(self.reveal, "w", encoding="utf-8") as f:
            json.dump(reveal, f)
        code, out = self.run_main()
        self.assertEqual(code, 2)
        self.assertIn("no given reveal scored this hash", out)

    def test_wrong_protocol_refused(self):
        code, out = self.run_main("--protocol", "1")
        self.assertEqual(code, 2)
        self.assertIn("expected v1", out)


def make_reveal_v3(z, head_hash, uid=12, n=40, seed=1, epoch="e00099999"):
    """A v3 reveal as the validator publishes it: menu A's index space for a 53-entry head,
    menu B's (with its two stamped hashes) for a head that names an entry menu B added."""
    if not set(map(str, z["models"])) - set(subnet.menu(3)):
        return make_reveal(z, head_hash, uid=uid, n=n, version=3, seed=seed, epoch=epoch)
    qids = [f"q{i:04d}" for i in range(n)]
    prompts = {q: f"question {q}?" for q in qids}
    H = unit_rows(n, seed)
    index = subnet.menu_b(3)
    picks = subnet.benchmark_picks(z, H, 3)
    shuffled = qids[:]
    random.Random(seed).shuffle(shuffled)
    b_table, b_tokens = subnet.MENU_B[3]
    reveal = {"epoch_id": epoch, "protocol_version": 3,
              "routing_protocol": subnet.routing_identity(1), "models": index,
              "environment": {"epoch": {
                  "menu_v3b": c.file_hash(os.path.join(subnet.SUBNET_DATA, b_table)),
                  "tokens_v3b": c.file_hash(os.path.join(subnet.SUBNET_DATA, b_tokens))}},
              "questions": [{"question_id": q, "prompt": prompts[q]} for q in shuffled],
              "head_hashes": {str(uid): head_hash},
              "routing_decisions": {str(uid): [index.index(str(z["models"][i])) for i in picks]},
              "v2_state": {"owners": {head_hash: "5SyntheticHotkey"}},
              "champion": {"event": "first", "champion": head_hash}}
    by_prompt = {prompts[q]: H[i] for i, q in enumerate(qids)}

    def embed(ps):
        return np.stack([by_prompt[p] for p in ps])
    return reveal, embed


class LandHeadV3(unittest.TestCase):
    """Landing a protocol v3 head: its rows are `model@effort` entries, and from menu B
    (fugal-subnet v0.6.0) a head may carry the 7 added entries."""

    def setUp(self):
        import land_head
        self.land_head = land_head
        self.tmp = tempfile.TemporaryDirectory()
        self.listing = land_head.openrouter_ids

    def tearDown(self):
        self.land_head.openrouter_ids = self.listing
        self.tmp.cleanup()

    def head(self, manifest_name):
        with open(os.path.join(subnet.SUBNET_DATA, manifest_name), encoding="utf-8") as f:
            manifest = json.load(f)
        models = [r["id"] for r in manifest["models"]]
        z = make_subnet_head(3, models=models, seed=5, manifest=manifest)
        data = npz_bytes(z)
        path = os.path.join(self.tmp.name, "head.npz")
        with open(path, "wb") as f:
            f.write(data)
        return path, subnet.load_head_bytes(data), hashlib.sha256(data).hexdigest()

    def land(self, manifest_name, *extra, listed=None):
        path, z, h = self.head(manifest_name)
        reveal, embed = make_reveal_v3(z, h)
        rp = os.path.join(self.tmp.name, "reveal.json")
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(reveal, f)
        if listed is not None:
            self.land_head.openrouter_ids = lambda: set(listed)
        argv = [path, "--sha256", h, "--reveal", rp, "--protocol", "3",
                "--out-dir", os.path.join(self.tmp.name, "heads"), "--cache", "", *extra]
        with clean_env(), contextlib.redirect_stdout(io.StringIO()) as out:
            code = self.land_head.main(argv, embed=embed)
        return code, out.getvalue(), z

    def provider_ids(self, z):
        return {str(m).split("@", 1)[0] for m in z["models"]}

    def test_a_menu_b_head_lands(self):
        code, out, z = self.land("benchmark_tokens_v3b.json")
        self.assertEqual(len(z["models"]), 60)
        self.assertEqual(code, 0, out)

    def test_an_entry_on_neither_menu_is_refused(self):
        with open(os.path.join(subnet.SUBNET_DATA, "benchmark_tokens_v3b.json"), encoding="utf-8") as f:
            self.assertNotIn("openai/gpt-6.2-sol@xhigh", {r["id"] for r in json.load(f)["models"]})
        self.assertEqual(self.land_head.off_menu(3, ["openai/gpt-6.2-sol@high", "openai/gpt-6.2-sol@xhigh"]),
                         ["openai/gpt-6.2-sol@xhigh"])

    def test_openrouter_check_compares_provider_ids_not_entry_ids(self):
        for manifest in ("benchmark_tokens_v3.json", "benchmark_tokens_v3b.json"):
            path, z, _ = self.head(manifest)
            code, out, _ = self.land(manifest, "--check-openrouter", listed=self.provider_ids(z))
            self.assertEqual(code, 0, out)
            self.assertIn("all listed on OpenRouter", out)

    def test_openrouter_check_names_the_entries_of_a_delisted_model(self):
        path, z, _ = self.head("benchmark_tokens_v3.json")
        listed = self.provider_ids(z) - {"openai/gpt-6.1-sol"}
        code, out, _ = self.land("benchmark_tokens_v3.json", "--check-openrouter", listed=listed)
        self.assertEqual(code, 2)
        self.assertIn("not listed on OpenRouter today", out)
        self.assertIn("openai/gpt-6.1-sol@high", out)
        self.assertNotIn("anthropic/", out.split("not listed on OpenRouter today")[1])

    def test_v2_openrouter_check_still_uses_the_id_as_it_is(self):
        self.assertEqual(self.land_head.provider_models(2, ["a/b", "c/d:free"]),
                         {"a/b": ["a/b"], "c/d:free": ["c/d:free"]})


class ParityCacheDir(unittest.TestCase):
    """The parity cache defaults into the checkout; a service user that cannot write there
    (the site box runs land_head as another user) gets its own cache instead of a crash."""

    def test_default_is_the_checkout_when_writable(self):
        with tempfile.TemporaryDirectory() as repo:
            self.assertEqual(subnet.default_parity_cache(repo, env={}),
                             os.path.join(repo, "artifacts", "parity_cache"))

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "needs a directory this user cannot write")
    def test_falls_back_to_the_user_cache_when_the_checkout_is_read_only(self):
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as home:
            os.chmod(repo, 0o555)
            try:
                got = subnet.default_parity_cache(repo, env={"XDG_CACHE_HOME": home})
            finally:
                os.chmod(repo, 0o755)
            self.assertEqual(got, os.path.join(home, "fugal", "parity_cache"))

    def test_the_variable_wins(self):
        with tempfile.TemporaryDirectory() as repo:
            self.assertEqual(subnet.default_parity_cache(repo, env={"FUGAL_PARITY_CACHE": "/x/y"}), "/x/y")

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "needs a directory this user cannot write")
    def test_an_unwritable_cache_does_not_stop_the_embedding(self):
        with tempfile.TemporaryDirectory() as d:
            os.chmod(d, 0o555)
            try:
                e = subnet.Embedder("unused", os.path.join(d, "cache"))
                e._router = type("R", (), {"embed_questions": staticmethod(
                    lambda ps, batch_size=1: unit_rows(len(ps)))})()
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    H = e(["one?", "two?"])
            finally:
                os.chmod(d, 0o755)
            self.assertEqual(H.shape, (2, 1024))
            self.assertIn("parity cache", err.getvalue())


@NEEDS_SHIPPED_HEAD
class HeadIdentity(unittest.TestCase):
    def test_july_head_is_research_with_its_own_provenance(self):
        with clean_env():
            head = router.load_head(JULY, router.load_prices(router.PRICES)[0])
        ident = router.head_identity(JULY, head)
        with open(JULY, "rb") as f:
            self.assertEqual(ident["head_sha256"], hashlib.sha256(f.read()).hexdigest())
        self.assertEqual((ident["source"], ident["models"], ident["format"]), ("research", 17, "v1"))
        self.assertEqual(ident["provenance"], head.provenance or None)
        json.dumps(ident)                                 # serialisable for /health

    def test_subnet_head_reports_only_a_matching_landing_record(self):
        z = make_subnet_head(2)
        data = npz_bytes(z)
        sha = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as d, clean_env():
            p = os.path.join(d, sha + ".npz")
            with open(p, "wb") as f:
                f.write(data)
            head = router.load_head(p, subnet.price_table(2))
            ident = router.head_identity(p, head)
            self.assertEqual((ident["source"], ident["epoch"], ident["protocol"]), ("subnet", None, 2))
            self.assertEqual(ident["profile"], c.PROFILE_ID)
            rec = {"head_sha256": sha, "netuid": 70, "epoch": "e00012345", "uid": 9,
                   "hotkey": "5Hk", "landed_at": "2026-11-11T00:00:00+00:00"}
            with open(router.landing_record_path(p), "w", encoding="utf-8") as f:
                json.dump(rec, f)
            ident = router.head_identity(p, head)
            self.assertEqual({k: ident[k] for k in ("netuid", "epoch", "uid", "hotkey", "landed_at")},
                             {k: rec[k] for k in ("netuid", "epoch", "uid", "hotkey", "landed_at")})
            with open(router.landing_record_path(p), "w", encoding="utf-8") as f:
                json.dump(dict(rec, head_sha256="0" * 64), f)        # record for another head
            self.assertIsNone(router.head_identity(p, head)["epoch"])


class GateEstimators(unittest.TestCase):
    def test_exploration_replicas_collapse_to_one_unit(self):
        import gate_c
        prices = subnet.price_table(2)
        m = subnet.menu(2)[0]
        r = {"epoch_id": "e1", "exploration": [
            {"question_id": "q", "model": m, "correct": True, "prompt_tokens": 10, "completion_tokens": 0},
            {"question_id": "q", "model": m, "correct": False, "prompt_tokens": 10, "completion_tokens": 0},
            {"question_id": "q", "model": m, "correct": True, "failed": True}]}
        units, failed = gate_c.exploration_units([r], prices)
        self.assertEqual((len(units), failed), (1, 1))
        u = units[("e1", "q")]
        self.assertEqual((u["acc"], u["replicas"]), (0.5, 2))
        self.assertAlmostEqual(u["cost"], 10 * prices[m][0])

    def test_scored_units_follow_the_candidates_own_decisions(self):
        import gate_c
        z = make_subnet_head(2)
        sha = hashlib.sha256(npz_bytes(z)).hexdigest()
        reveal, _ = make_reveal(z, sha, n=10)
        qids, _ = subnet.scored_questions(reveal)
        picks = [reveal["models"][i] for i in reveal["routing_decisions"]["7"]]
        reveal["shared_grades"] = [{"question_id": q, "model": p, "grade": float(i % 2),
                                    "completion_tokens": 100.0} for i, (q, p) in enumerate(zip(qids, picks, strict=True))]
        reveal["failed"] = {"7": [qids[0]]}
        units, failed, missing = gate_c.scored_units([reveal], sha, subnet.price_table(2))
        self.assertEqual((len(units), failed, missing), (10, 1, 0))
        self.assertEqual(sum(u["acc"] for u in units), 5.0)     # odd indices correct, q0 failed anyway

    def test_bootstrap_interval_brackets_the_mean(self):
        import gate_c
        rng = np.random.default_rng(0)
        m, (lo, hi) = gate_c.boot([0, 1] * 50, 500, rng)
        self.assertTrue(lo < m < hi and abs(m - .5) < 1e-12)
        d, (dlo, dhi) = gate_c.boot_diff([1] * 40, [0] * 40, 200, rng)
        self.assertEqual((d, dlo, dhi), (1.0, 1.0, 1.0))


HEADS_DIR = os.environ.get("FUGAL_SUBNET_HEADS", "")


@unittest.skipUnless(os.path.isdir(HEADS_DIR), "real miner heads not present locally (FUGAL_SUBNET_HEADS)")
class RealMinerHeads(unittest.TestCase):
    """Read-only checks on real heads kept OUTSIDE the repo. Each file's name is its sha256."""

    def test_every_local_head_is_a_v1_success_head_core_can_price(self):
        files = sorted(glob.glob(os.path.join(HEADS_DIR, "*.npz")))
        self.assertTrue(files)
        for p in files:
            with self.subTest(head=os.path.basename(p)[:12]):
                with open(p, "rb") as f:
                    data = f.read()
                z = subnet.load_head_bytes(data)
                version = subnet.protocol_of(z)
                self.assertEqual(version, 1)
                self.assertTrue(set(map(str, z["models"])) <= set(subnet.menu(version)))
                with clean_env():
                    head, prices_path = subnet.serving_head(p)
                self.assertEqual(prices_path, subnet.price_table_path(1))
                np.testing.assert_array_equal(head.mean_cost, subnet.benchmark_costs(z, version))
                name = os.path.basename(p)[:-4]
                if len(name) == 64:
                    self.assertEqual(hashlib.sha256(data).hexdigest(), name)


if __name__ == "__main__":
    unittest.main()
