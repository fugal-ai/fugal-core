# Fugal — Apache-2.0. See NOTICE.
"""A pinned backbone profile other than the stock one, and the router's input cap.

The stock profile (success_contract.PROFILE: Qwen3-0.6B at a pinned revision, the routing
system prompt, right truncation at 2,048 tokens, attention-mask mean pool with L2) is what
every subnet head is fit under. A head names its profile by `profile_id`, the sha256 of the
profile's canonical JSON, so the profile (backbone, prompt, input cap, truncation, pooling)
is part of the head's identity: a head fit under another profile is refused, never served
with the wrong one.

THE PINNED PROFILE (`FUGAL_BACKBONE_PROFILE`). A head fit on another backbone (the launch
router on Qwen3.5-0.8B, 2026-12-16) is served by naming a profile file:

    {
      "schema": "fugal-backbone-profile/1",
      "profile": { ...exactly the stock profile's keys... },
      "files":   { "<file name>": "<sha256>", ... }
    }

- `profile` is the dict whose `digest` is the head's `profile_id`. It must have exactly the
  stock profile's keys, and every rule the code does not parameterise must equal the stock
  one: the transcript `format`, the `pooling`, `truncation_side` and `padding_side`
  "right", `device` "cpu", `dtype` "float32", `tokenizer_revision` equal to
  `model_revision`. What may differ: `version`, `model`, `model_revision`,
  `tokenizer_revision`, `system_prompt` and `max_length` (1 to 32,768).
- `files` pins every file of the backbone directory transformers may load (the weights,
  their index, the config, the tokenizer); `FUGAL_MODEL` names that directory, and it is
  checked byte for byte before the backbone loads (`check_backbone`). A file transformers
  could prefer that is not pinned stops the load.
- The backbone is loaded with `AutoModel` (its `last_hidden_state`), as the launch router's
  embeddings were made.
- A head is served under it only when its `profile_id` is this profile's and its
  `backbone_revision` is the profile's `model_revision`, and only as a format-2 head
  (fugal/head_v2.py). Heads under the stock profile are served exactly as before, with the
  stock backbone path, whether or not a profile file is set.

Unset (the default), nothing here is read and the router behaves as before.

THE COMPUTE DTYPE (`FUGAL_ROUTER_COMPUTE_DTYPE`, 2026-12-17). Unset or `float32`: the
backbone runs in CPU float32, as every head's embeddings were made (the profile's `dtype`).
`bfloat16`: the backbone's weights and matmuls run in bfloat16 (Intel AMX on Sapphire Rapids
does these in hardware), while the pooling, the L2 norm and the head stay float32. The
profile and the head's identity do not change: this is a serving setting, accepted only
after a measured gate (bf16 picks equal the float32 picks on >= 99% of a head's held-out
questions), and it is reported beside the head (`compute`) so a reader sees which ran.

THE INPUT CAP (`FUGAL_ROUTER_MAX_INPUT_TOKENS`). A success-contract head reads at most its
profile's `max_length` tokens of `system: {system_prompt}\\nuser: {question}`, truncated on
the right (the first tokens are kept): the same rule its training embeddings were made
with, so a served pick is the offline pick. That cap is recorded in the head itself, through
`profile_id`. Setting the variable states the cap the operator expects (2,048 for the
launch router): a head whose recorded cap differs, or a legacy head that records none (it
reads the whole transcript), is refused at load. Unset: no check, as before.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from fugal import success_contract as success

SCHEMA = "fugal-backbone-profile/1"
PROFILE_ENV = "FUGAL_BACKBONE_PROFILE"
CAP_ENV = "FUGAL_ROUTER_MAX_INPUT_TOKENS"
DTYPE_ENV = "FUGAL_ROUTER_COMPUTE_DTYPE"
COMPUTE_DTYPES = ("float32", "bfloat16")
# CPU flags that say what bfloat16 runs on (from /proc/cpuinfo; Linux only).
_CPU_FLAGS = ("amx_bf16", "amx_tile", "avx512_bf16", "avx512f")
MAX_PROFILE_BYTES = 64 * 1024
MAX_LENGTH_LIMIT = 32768
# What the code does not parameterise: a profile that says otherwise is refused.
FIXED = {
    "format": success.PROFILE["format"],
    "pooling": success.PROFILE["pooling"],
    "truncation_side": "right",
    "padding_side": "right",
    "device": "cpu",
    "dtype": "float32",
}
_HEX64 = re.compile(r"[0-9a-f]{64}")
# Files transformers may load a model or tokenizer from. Every one present in the backbone
# directory must be pinned (check_backbone), so nothing unpinned can be preferred.
_LOADABLE_SUFFIXES = {".safetensors", ".bin", ".py", ".json", ".model", ".txt", ".jinja",
                      ".tiktoken", ".pt", ".pth", ".gguf", ".msgpack", ".h5"}


class ProfileError(ValueError):
    """A profile file, a backbone or a cap that cannot be used."""


@dataclass(frozen=True)
class BackboneProfile:
    profile: dict
    files: dict
    profile_id: str
    source: str = ""

    @property
    def max_length(self) -> int:
        return int(self.profile["max_length"])

    @property
    def system_prompt(self) -> str:
        return str(self.profile["system_prompt"])

    @property
    def model(self) -> str:
        return str(self.profile["model"])

    @property
    def revision(self) -> str:
        return str(self.profile["model_revision"])

    def describe(self) -> dict:
        """Public facts for /health: no path, nothing secret."""
        return {"profile_id": self.profile_id, "version": self.profile["version"],
                "model": self.model, "model_revision": self.revision,
                "max_input_tokens": self.max_length,
                "truncation_side": self.profile["truncation_side"]}


STOCK = BackboneProfile(dict(success.PROFILE), dict(success.BACKBONE_FILES), success.PROFILE_ID,
                        "stock")


def parse(doc, source: str = "") -> BackboneProfile:
    """A profile file's JSON as a BackboneProfile, or ProfileError."""
    if not isinstance(doc, dict) or set(doc) != {"schema", "profile", "files"}:
        raise ProfileError("a profile file is {schema, profile, files}")
    if doc["schema"] != SCHEMA:
        raise ProfileError(f"schema must be {SCHEMA}")
    p, files = doc["profile"], doc["files"]
    if not isinstance(p, dict) or set(p) != set(success.PROFILE):
        raise ProfileError(f"profile must have exactly the keys {sorted(success.PROFILE)}")
    for key, want in FIXED.items():
        if p[key] != want:
            raise ProfileError(f"profile {key} must be {want!r}: the code supports no other")
    for key in ("version", "model", "model_revision", "tokenizer_revision", "system_prompt"):
        if not isinstance(p[key], str) or not p[key].strip():
            raise ProfileError(f"profile {key} must be a nonempty string")
    if p["tokenizer_revision"] != p["model_revision"]:
        raise ProfileError("profile tokenizer_revision must equal model_revision")
    ml = p["max_length"]
    if isinstance(ml, bool) or not isinstance(ml, int) or not 1 <= ml <= MAX_LENGTH_LIMIT:
        raise ProfileError(f"profile max_length must be an integer in [1, {MAX_LENGTH_LIMIT}]")
    if not isinstance(files, dict) or not files:
        raise ProfileError("files must name every backbone file with its sha256")
    for name, sha in files.items():
        if (not isinstance(name, str) or not name or "/" in name or "\\" in name
                or name.startswith(".")):
            raise ProfileError(f"bad file name {name!r}")
        if not isinstance(sha, str) or not _HEX64.fullmatch(sha):
            raise ProfileError(f"file {name}: sha256 must be 64 lowercase hex")
    if "config.json" not in files or not any(n.endswith(".safetensors") for n in files):
        raise ProfileError("files must include config.json and the .safetensors weights")
    return BackboneProfile(dict(p), dict(files), success.digest(p), source)


def load(path) -> BackboneProfile:
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise ProfileError(f"{PROFILE_ENV}: cannot read {path} ({type(e).__name__})") from None
    if len(data) > MAX_PROFILE_BYTES:
        raise ProfileError(f"{PROFILE_ENV}: {path} is larger than {MAX_PROFILE_BYTES} bytes")
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ProfileError(f"{PROFILE_ENV}: {path} is not JSON") from None
    return parse(doc, str(path))


def pinned() -> BackboneProfile | None:
    """The profile `FUGAL_BACKBONE_PROFILE` names, read now; None when unset."""
    path = (os.environ.get(PROFILE_ENV) or "").strip()
    return load(path) if path else None


def for_head(profile_id: str, backbone_revision: str) -> BackboneProfile:
    """The profile a head's identity names: the stock one, or the pinned one when it names
    exactly that; ProfileError ("unsupported profile_id") otherwise."""
    if profile_id == STOCK.profile_id:
        if backbone_revision != STOCK.revision:
            raise ProfileError("unsupported backbone_revision")
        return STOCK
    p = pinned()
    if p is not None and profile_id == p.profile_id:
        if backbone_revision != p.revision:
            raise ProfileError("unsupported backbone_revision")
        return p
    raise ProfileError("unsupported profile_id")


def configured_cap() -> int | None:
    """`FUGAL_ROUTER_MAX_INPUT_TOKENS`, or None when unset."""
    raw = (os.environ.get(CAP_ENV) or "").strip()
    if not raw:
        return None
    if not raw.isdigit() or not 1 <= int(raw) <= MAX_LENGTH_LIMIT:
        raise ProfileError(f"{CAP_ENV} must be a whole number of tokens in [1, {MAX_LENGTH_LIMIT}]")
    return int(raw)


def check_cap(head_cap: int | None) -> None:
    """Refuse a head whose recorded input cap is not the configured one (no-op unset)."""
    want = configured_cap()
    if want is None:
        return
    if head_cap is None:
        raise ProfileError(f"{CAP_ENV}={want}, but this head records no input cap (a legacy "
                           f"head reads the whole transcript): refused")
    if head_cap != want:
        raise ProfileError(f"{CAP_ENV}={want}, but this head was fit reading at most "
                           f"{head_cap} tokens: refused (its picks would not be its offline "
                           f"picks)")


def compute_dtype() -> str:
    """`FUGAL_ROUTER_COMPUTE_DTYPE`: "float32" (unset, the default) or "bfloat16"."""
    raw = (os.environ.get(DTYPE_ENV) or "").strip().lower()
    if not raw:
        return "float32"
    if raw not in COMPUTE_DTYPES:
        raise ProfileError(f"{DTYPE_ENV} must be one of {', '.join(COMPUTE_DTYPES)}")
    return raw


def cpu_flags(path="/proc/cpuinfo") -> dict:
    """Which of the bfloat16-relevant CPU flags this machine shows (empty off Linux)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("flags"):
                    have = set(line.split(":", 1)[1].split())
                    return {flag: flag in have for flag in _CPU_FLAGS}
    except OSError:
        pass
    return {}


def compute_facts(dtype: str) -> dict:
    """Public facts for /health: the dtype the backbone runs in and what the CPU offers."""
    out = {"dtype": dtype, "cpu_flags": cpu_flags()}
    try:
        import torch
        out["torch_cpu_capability"] = torch.backends.cpu.get_cpu_capability()
        out["threads"] = torch.get_num_threads()
    except Exception:  # pragma: no cover - torch missing or too old
        pass
    return out


def check_backbone(directory, bp: BackboneProfile) -> None:
    """Every pinned file has its sha256, and no loadable file is unpinned."""
    directory = Path(directory)
    for name, expected in bp.files.items():
        path = directory / name
        if not path.is_file() or success.file_hash(path) != expected:
            raise ProfileError(f"backbone/tokenizer identity mismatch: {name}")
    permitted = set(bp.files) | {"generation_config.json"}
    for path in directory.iterdir():
        if path.suffix in _LOADABLE_SUFFIXES and path.name not in permitted:
            raise ProfileError(f"unexpected model loading file: {path.name}")


def format_question(question, bp: BackboneProfile) -> str:
    if not isinstance(question, str):
        raise ValueError("question must be a string")
    return bp.profile["format"].format(system=bp.system_prompt, question=question)


def tokenize(tokenizer, questions, bp: BackboneProfile):
    """success_contract.tokenize under `bp`: right padding and truncation at max_length."""
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer([format_question(q, bp) for q in questions], padding=True,
                     truncation=True, max_length=bp.max_length, return_tensors="pt")


def embed(tokenizer, model, questions, bp: BackboneProfile, batch_size=8, dtype="float32"):
    """success_contract.embed under `bp` (mask mean, L2, on the CPU). The backbone runs in
    `dtype` (float32, or bfloat16 by FUGAL_ROUTER_COMPUTE_DTYPE); the pooling and the norm
    are float32 either way."""
    import numpy as np
    import torch
    if dtype not in COMPUTE_DTYPES:
        raise ValueError(f"dtype must be one of {COMPUTE_DTYPES}")
    p = next(model.parameters())
    if p.device.type != "cpu" or p.dtype != getattr(torch, dtype):
        raise ValueError(f"success embeddings require a CPU {dtype} backbone")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    rows = []
    with torch.inference_mode():
        for start in range(0, len(questions), batch_size):
            inputs = tokenize(tokenizer, questions[start:start + batch_size], bp)
            outputs = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs * mask).sum(1) / mask.sum(1).clamp_min(1)
            rows.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
    return np.concatenate(rows) if rows else np.empty((0, 1024), dtype=np.float32)
