# Fugal — Apache-2.0. See NOTICE.
"""What a subnet head's rows mean, and how each row is called upstream.

A head trained on the Fugal subnet is a success-contract head (docs/SUCCESS_CONTRACT.md)
whose rows are the subnet's menu entries. Which menu it belongs to is declared inside the
head itself: its `cost_profile_id` is the identity of the token manifest it was fit
against, and each subnet protocol pins exactly one manifest. So the product never guesses:

    cost_profile_id == identity(benchmark_tokens_v3.json or _v3b.json) -> protocol v3
    cost_profile_id == identity(benchmark_tokens_v2.json)             -> protocol v2
    anything else                                                   -> not a subnet head

From protocol v3 a row is a WAY OF CALLING a model, not a model: `openai/gpt-6.1-sol@high`
is GPT-6.1 Sol at high reasoning effort, with its own answer budget and its own pinned
OpenRouter hosts. The subnet scored the head's odds on exactly those calls, so the product
must send exactly those request fields, or the odds describe a different call than the one
it makes. `request_for` below mirrors fugal_subnet.routing_protocol.request_for byte for
byte (tests/test_v3_heads.py checks it against a subnet checkout when one is available).

The data files are vendored verbatim from one subnet commit; data/subnet/SOURCE.json names
it and pins every file's hash.
"""
from __future__ import annotations

import hashlib
import json
import os

from fugal import success_contract as success

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBNET_DIR = os.path.join(REPO, "data", "subnet")

# v3 heads are served from menu B's table: menu A's rows verbatim plus the 7 entries menu B
# adds (fugal-subnet v0.6.0), so a 53-entry (menu A) and a 60-entry (menu B) head both resolve.
MENUS = {2: "models_v2.json", 3: "models_v3b.json"}
MANIFESTS = {2: "benchmark_tokens_v2.json", 3: "benchmark_tokens_v3.json"}

# The subnet's shared system prompt from protocol v3 (fugal_subnet/config.py
# HARNESS_SYSTEM_PROMPT_V3). Every v3 call the subnet scored carried it, so the product's
# worker calls carry the same text: a different instruction is a different call, with
# different odds. Pinned by hash in data/subnet/SOURCE.json.
SYSTEM_PROMPT_V3 = (
    "You are Fugal, a helpful AI assistant. Each message may be handled by a different "
    "underlying model, so keep one consistent voice and identity: never claim to be, or "
    "speculate about, any specific model or the company that built you. Be concise and "
    "direct. Use Markdown for structure and fenced code blocks with a language tag for "
    "code. If you are unsure or lack the information to answer, say so plainly instead of "
    "guessing. When a request says how to give the answer, such as a single letter, a "
    "final number at the end, a \\boxed{} result or one code block, follow that format "
    "exactly; it takes precedence over everything above."
)
SYSTEM_PROMPT_V3_SHA256 = "7b300e491b7a5d8cb9629b8799115c52983ddfb93f4981b145f85ce3f31591d1"


def _path(name):
    return os.path.join(SUBNET_DIR, name)


def load_menu(version: int) -> list[dict]:
    with open(_path(MENUS[int(version)])) as f:
        return json.load(f)


def load_manifest(version: int) -> dict:
    with open(_path(MANIFESTS[int(version)])) as f:
        return json.load(f)


def manifest_identity(version: int) -> str:
    """The identity a head fit against this protocol's token manifest carries."""
    return success.validate_manifest(load_manifest(version))


def head_protocol(z) -> int | None:
    """The subnet protocol a loaded success head belongs to, from its own declaration
    (fugal.subnet.protocol_of: protocol 1, 2, or 3 on menu A or B), or None when its cost
    profile is none of them (the caller then serves it with whatever sheet it was given)."""
    if "cost_profile_id" not in z:
        return None
    from fugal import subnet
    try:
        return subnet.protocol_of(z)
    except subnet.ParityError:
        return None


def prices(version: int) -> dict[str, tuple[float, float]]:
    """{entry_id: (USD per input token, USD per output token)}: the subnet's pinned prices."""
    return {r["id"]: (r["in"] / 1e6, r["out"] / 1e6) for r in load_menu(version)}


def api_model_of(entry_id: str) -> str:
    """The provider's model id of a menu entry id: the part before `@`."""
    return str(entry_id).split("@", 1)[0]


def request_for(version: int, entry_id: str, default_max_tokens: int, menu=None) -> dict:
    """The request fields for this menu entry, exactly as the subnet's harness sends them.

    v2: the model id as it is, the pinned `reasoning` if any, the given answer budget.
    v3: the entry's own `model` (default: the id before `@`), `reasoning`, `max_tokens`
    (default: the given budget) and `provider` (pinned order, no fallbacks).
    """
    version = int(version)
    rows = menu if menu is not None else load_menu(version)
    for r in rows:
        if r["id"] != entry_id:
            continue
        out = {"model": str(r.get("model") or api_model_of(entry_id)) if version >= 3 else entry_id,
               "max_tokens": int(r.get("max_tokens") or default_max_tokens) if version >= 3
               else int(default_max_tokens)}
        if r.get("reasoning"):
            out["reasoning"] = dict(r["reasoning"])
        if version >= 3 and r.get("provider"):
            out["provider"] = dict(r["provider"])
        return out
    raise KeyError(f"{entry_id!r} is not in the v{version} model list")


# The subnet's wall-clock deadline for one v3 call, by reasoning effort
# (fugal_subnet/config.py call_deadline_s). A v3 entry may think for up to ~128k tokens; a
# shorter client timeout would cut off exactly the long answers the head's odds assume.
CALL_DEADLINE_V3_S = {"minimal": 600.0, "low": 600.0, "medium": 900.0,
                      "high": 1800.0, "xhigh": 1800.0, "max": 1800.0}
CALL_DEADLINE_V3_DEFAULT_S = 900.0


def call_deadline_s(request: dict, default: float) -> float:
    """Timeout for an upstream call: the subnet's per-effort deadline for a v3 request
    (one that pins providers), `default` for anything else."""
    if not isinstance(request, dict) or "provider" not in request:
        return float(default)
    reasoning = request.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    if effort is None:
        return CALL_DEADLINE_V3_DEFAULT_S
    return CALL_DEADLINE_V3_S.get(str(effort), CALL_DEADLINE_V3_DEFAULT_S)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
