"""The pinned backbone profile (FUGAL_BACKBONE_PROFILE) and the router's input cap
(FUGAL_ROUTER_MAX_INPUT_TOKENS): fugal/backbone_profile.py. No torch, no backbone."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from fugal import backbone_profile as bp
from fugal import head_v2, router
from fugal import success_contract as success

REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO / "data" / "profiles" / "launch-q35_08b-2048-v1.json"
# The launch router's 0.8B head names this profile_id (its export manifest, 2026-12-16).
LAUNCH_PROFILE_ID = "75b6b74e42b4b97e4886478d834e7a14a5200f65fbc217c59f99869c32ff4d33"
LAUNCH_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


@contextmanager
def env(**values):
    keys = (bp.PROFILE_ENV, bp.CAP_ENV, bp.DTYPE_ENV)
    old = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        for k, v in values.items():
            os.environ[getattr(bp, k)] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def launch_doc():
    return json.loads(LAUNCH.read_text(encoding="utf-8"))


def v2_head(profile_id, revision, rows=2, hidden=4):
    rng = np.random.default_rng(0)
    return {
        "head_format": np.int64(2),
        "W1": (rng.standard_normal((hidden, 1024)) * 0.01).astype(np.float32),
        "b1": np.zeros(hidden, np.float32),
        "W2": (rng.standard_normal((rows, hidden)) * 0.1).astype(np.float32),
        "b2": np.zeros(rows, np.float32),
        "models": np.array([f"m/{i}@low" for i in range(rows)]),
        "contract": np.array(success.CONTRACT),
        "profile_id": np.array(profile_id),
        "backbone_revision": np.array(revision),
        "provenance": np.array("test head"),
        "lam": np.float64(1.0),
    }


class Profiles(unittest.TestCase):
    def test_the_launch_profile_file_is_the_launch_heads_profile(self):
        p = bp.load(LAUNCH)
        self.assertEqual(p.profile_id, LAUNCH_PROFILE_ID)
        self.assertEqual((p.model, p.revision, p.max_length), ("Qwen/Qwen3.5-0.8B", LAUNCH_REVISION, 2048))
        self.assertEqual(p.system_prompt, success.SYSTEM_PROMPT)
        self.assertEqual(p.describe()["truncation_side"], "right")

    def test_the_stock_profile_is_success_contracts(self):
        self.assertEqual(bp.STOCK.profile_id, success.PROFILE_ID)
        self.assertEqual(bp.STOCK.max_length, 2048)
        self.assertEqual(bp.parse({"schema": bp.SCHEMA, "profile": dict(success.PROFILE),
                                   "files": dict(success.BACKBONE_FILES)}).profile_id,
                         success.PROFILE_ID)

    def test_what_the_code_does_not_parameterise_is_refused(self):
        bad = []
        for key, value in (("format", "user: {question}"), ("pooling", "last-token"),
                           ("truncation_side", "left"), ("padding_side", "left"),
                           ("device", "cuda"), ("dtype", "bfloat16"),
                           ("tokenizer_revision", "0" * 40), ("max_length", 0),
                           ("max_length", 40000), ("max_length", True), ("model", "")):
            d = launch_doc()
            d["profile"][key] = value
            bad.append(d)
        d = launch_doc()
        d["profile"]["extra"] = 1
        bad.append(d)
        d = launch_doc()
        del d["files"]["config.json"]
        bad.append(d)
        d = launch_doc()
        d["files"]["config.json"] = "AB" * 32
        bad.append(d)
        d = launch_doc()
        d["files"]["../x.json"] = "ab" * 32
        bad.append(d)
        d = launch_doc()
        d["schema"] = "other/1"
        bad.append(d)
        for d in bad:
            with self.assertRaises(bp.ProfileError):
                bp.parse(d)

    def test_another_cap_is_another_profile(self):
        d = launch_doc()
        d["profile"]["max_length"] = 4096
        self.assertNotEqual(bp.parse(d).profile_id, LAUNCH_PROFILE_ID)


class HeadIdentity(unittest.TestCase):
    def test_a_head_on_the_pinned_profile_is_refused_unless_the_profile_is_set(self):
        z = v2_head(LAUNCH_PROFILE_ID, LAUNCH_REVISION)
        with env():
            with self.assertRaisesRegex(ValueError, "unsupported profile_id"):
                head_v2.validate(z)
        with env(PROFILE_ENV=str(LAUNCH)):
            head_v2.validate(z)
            self.assertEqual(bp.for_head(LAUNCH_PROFILE_ID, LAUNCH_REVISION).profile_id,
                             LAUNCH_PROFILE_ID)
            with self.assertRaisesRegex(ValueError, "unsupported backbone_revision"):
                head_v2.validate(v2_head(LAUNCH_PROFILE_ID, success.REVISION))

    def test_stock_heads_are_unchanged_with_or_without_a_profile(self):
        z = v2_head(success.PROFILE_ID, success.REVISION)
        for kw in ({}, {"PROFILE_ENV": str(LAUNCH)}):
            with env(**kw):
                head_v2.validate(z)
                self.assertIs(bp.for_head(success.PROFILE_ID, success.REVISION), bp.STOCK)
        with env(), self.assertRaisesRegex(ValueError, "unsupported backbone_revision"):
            head_v2.validate(v2_head(success.PROFILE_ID, LAUNCH_REVISION))

    def test_identity_names_the_backbone_and_the_cap(self):
        pinned = bp.load(LAUNCH)
        head = router.Head(["m/0@low"], None, None, np.zeros(1), 1.0, "standalone",
                           success.CONTRACT, LAUNCH_REVISION, "test", None, profile=pinned)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.npz")
            Path(p).write_bytes(b"x")
            ident = router.head_identity(p, head)
            self.assertEqual((ident["profile"], ident["backbone"], ident["input_cap_tokens"]),
                             (LAUNCH_PROFILE_ID, "Qwen/Qwen3.5-0.8B", 2048))
            legacy = head._replace(fmt="v2", profile=None)
            self.assertIsNone(router.head_identity(p, legacy)["input_cap_tokens"])


class InputCap(unittest.TestCase):
    def test_unset_checks_nothing(self):
        with env():
            bp.check_cap(None)
            bp.check_cap(512)

    def test_the_heads_recorded_cap_must_be_the_configured_one(self):
        with env(CAP_ENV="2048"):
            bp.check_cap(2048)
            with self.assertRaisesRegex(bp.ProfileError, "at most 4096 tokens"):
                bp.check_cap(4096)
            with self.assertRaisesRegex(bp.ProfileError, "records no input cap"):
                bp.check_cap(None)

    def test_a_bad_setting_is_refused(self):
        for raw in ("0", "-1", "2k", "99999"):
            with env(CAP_ENV=raw), self.assertRaises(bp.ProfileError):
                bp.configured_cap()


class ComputeDtype(unittest.TestCase):
    """FUGAL_ROUTER_COMPUTE_DTYPE: float32 unless bfloat16 is asked for; nothing else."""

    def test_default_is_float32(self):
        with env():
            self.assertEqual(bp.compute_dtype(), "float32")

    def test_bfloat16_and_float32_are_accepted(self):
        for raw, want in (("bfloat16", "bfloat16"), (" BFloat16 ", "bfloat16"),
                          ("float32", "float32")):
            with env(DTYPE_ENV=raw):
                self.assertEqual(bp.compute_dtype(), want)

    def test_anything_else_is_refused(self):
        for raw in ("bf16", "float16", "int8", "fp32"):
            with env(DTYPE_ENV=raw), self.assertRaises(bp.ProfileError):
                bp.compute_dtype()

    def test_cpu_flags_read_from_cpuinfo(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "cpuinfo")
            path.write_text("processor : 0\nflags : fpu avx512f amx_tile amx_bf16 sse\n")
            self.assertEqual(bp.cpu_flags(str(path)), {"amx_bf16": True, "amx_tile": True,
                                                       "avx512_bf16": False, "avx512f": True})
            self.assertEqual(bp.cpu_flags(str(Path(d, "missing"))), {})

    def test_embed_refuses_a_backbone_of_another_dtype(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        model = torch.nn.Linear(2, 2)
        with self.assertRaisesRegex(ValueError, "CPU bfloat16 backbone"):
            bp.embed(None, model, ["q"], bp.STOCK, dtype="bfloat16")
        with self.assertRaisesRegex(ValueError, "dtype must be one of"):
            bp.embed(None, model, ["q"], bp.STOCK, dtype="float16")
        with self.assertRaisesRegex(ValueError, "CPU float32 backbone"):
            bp.embed(None, model.to(torch.bfloat16), ["q"], bp.STOCK)


class Backbone(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = Path(self.dir.name)
        files = {"config.json": b"{}", "model.safetensors": b"weights", "tokenizer.json": b"tok"}
        for name, data in files.items():
            (self.d / name).write_bytes(data)
        self.profile = bp.parse({"schema": bp.SCHEMA, "profile": dict(launch_doc()["profile"]),
                                 "files": {n: success.file_hash(self.d / n) for n in files}})

    def tearDown(self):
        self.dir.cleanup()

    def test_every_file_is_checked_and_nothing_unpinned_may_load(self):
        bp.check_backbone(self.d, self.profile)
        (self.d / "generation_config.json").write_bytes(b"{}")
        bp.check_backbone(self.d, self.profile)  # never read for an embedding
        (self.d / "chat_template.jinja").write_bytes(b"x")
        with self.assertRaisesRegex(bp.ProfileError, "unexpected model loading file"):
            bp.check_backbone(self.d, self.profile)
        (self.d / "chat_template.jinja").unlink()
        (self.d / "model.safetensors").write_bytes(b"other weights")
        with self.assertRaisesRegex(bp.ProfileError, "identity mismatch: model.safetensors"):
            bp.check_backbone(self.d, self.profile)

    def test_tokenize_is_the_training_rule(self):
        seen = {}

        class Tok:
            pad_token_id = None
            eos_token = "<eos>"

            def __call__(self, texts, **kw):
                seen.update(kw, texts=texts, side=(self.truncation_side, self.padding_side))
                return {}

        p = copy.deepcopy(self.profile)
        bp.tokenize(Tok(), ["What is 15% of 240?"], p)
        self.assertEqual(seen["texts"], [success.format_question("What is 15% of 240?")])
        self.assertEqual((seen["max_length"], seen["truncation"], seen["side"]),
                         (2048, True, ("right", "right")))


if __name__ == "__main__":
    unittest.main()
