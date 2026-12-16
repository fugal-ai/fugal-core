#!/usr/bin/env python3
# Fugal — Apache-2.0. See NOTICE.
"""
router.py — the whole product, in one file.

A tiny router (one forward pass of Qwen3-0.6B, NO generation) predicts, per query,
which model has the best odds-vs-price trade. Then it calls that ONE model and
returns its answer. That is the entire system:

    h = hidden_state(question)             # one forward pass, ~1s on a CPU core
    p = sigmoid(W @ h + b)                 # P(each model solves this), 17 models
    utility = p - lambda * mean_cost       # odds, discounted by price
    worker  = argmax(utility)              # call this one, once

`W` is (17, 1024) and lives in data/router_head.npz — 73 KB. Each row is an
independent logistic head for one model, which is why you can route among a
SUBSET of the models for free (see `models=` / FUGAL_MODELS below): dropping a
row cannot disturb the others. Adding a NEW model cannot be done here — that
needs evidence for that model. See docs/HEAD_FORMAT.md.

Everything the routing decision conditions on is declared INSIDE the head artifact,
never hardcoded here: a v2 head carries per-model token statistics (so mean_cost is
computed from the CURRENT price sheet at load) and a `context` flag saying what
transcript distribution it was fit on (standalone questions vs multi-turn). The code
reads those declarations; upgrading routing behaviour means shipping a new head.

Serving (OpenAI + Anthropic wire shapes), the CLI, and the spend controls live in
serve.py. This file is the model.

PROVENANCE (Apache-2.0 §4(b)). The hidden-state extraction path (ROUTER_SYSTEM_PROMPT,
FugalRouter.format_transcript, FugalRouter.hidden) is derived from `openfugu/mini.py`,
Copyright 2026 The OpenFugu Contributors, Apache-2.0. The derived material has been
substantially modified. See NOTICE.
"""
from __future__ import annotations
import json, os, random, threading, time
from typing import NamedTuple

import numpy as np

from fugal import backbone_profile
from fugal import head_odds
from fugal import head_v2
from fugal import menu_v4
from fugal import subnet_menu
from fugal import success_contract as success

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The backbone. scripts/fetch_backbone.py puts it in artifacts/; point FUGAL_MODEL at any
# other Qwen3-0.6B checkout (e.g. the HuggingFace cache) to skip the copy.
os.environ.setdefault("FUGAL_MODEL", os.path.join(REPO, "artifacts", "Qwen3-0.6B"))

# The trained head. Override with FUGAL_HEAD to serve one you fit yourself
# (docs/HEAD_FORMAT.md gives the .npz contract).
HEAD = os.environ.get("FUGAL_HEAD") or os.path.join(REPO, "data", "router_head.npz")
PRICES = os.environ.get("FUGAL_PRICES") or os.path.join(REPO, "data", "models_2026-06.json")
# Protocol v4 heads are priced and called from the epoch's published menu, not a sheet:
# FUGAL_MENU is that menu's canonical bytes (named by their sha256). FUGAL_HEAD_POINTER names
# the pointer scripts/follow_champion.py keeps (head + menu); it is read only when FUGAL_HEAD
# is unset. docs/FOLLOWING_THE_CHAMPION.md.
MENU = os.environ.get("FUGAL_MENU") or None
HEAD_POINTER = None if os.environ.get("FUGAL_HEAD") else (os.environ.get("FUGAL_HEAD_POINTER") or None)


def serving_paths():
    """(head path, menu path or None) to serve: FUGAL_HEAD (+ FUGAL_MENU), else the pointer
    FUGAL_HEAD_POINTER names (the shipped head while it does not exist yet), else the shipped
    head. A pointer that cannot be read, or names bytes that are not its hash, stops the server
    rather than serving something else."""
    if not HEAD_POINTER:
        return HEAD, MENU
    if not os.path.lexists(HEAD_POINTER):
        # Nothing landed yet (or rolled back past the first switch): the configured head.
        print(f"[router] head pointer {HEAD_POINTER} does not exist yet; serving {HEAD}")
        return HEAD, MENU
    from fugal import subnet
    try:
        p = subnet.read_pointer(HEAD_POINTER)
    except subnet.ParityError as e:
        raise SystemExit(str(e)) from e
    if not os.path.exists(p["head_path"]) or success.file_hash(p["head_path"]) != p["head_sha256"]:
        raise SystemExit(f"head pointer {HEAD_POINTER} names {p['head_sha256'][:16]}..., and "
                         f"{p['head_path']} is missing or holds other bytes")
    return p["head_path"], MENU or p["menu_path"]


def serving_protocol():
    """The subnet protocol of a head served from a menu: the pointer's `protocol` when the
    pointer is what is served, else FUGAL_PROTOCOL (4 when unset, as before v5). A value that
    is not a menu protocol stops the server."""
    proto = None
    if HEAD_POINTER and os.path.lexists(HEAD_POINTER):
        from fugal import subnet
        try:
            proto = subnet.read_pointer(HEAD_POINTER).get("protocol")
        except subnet.ParityError as e:
            raise SystemExit(str(e)) from e
    if proto is None:
        raw = os.environ.get("FUGAL_PROTOCOL", "").strip()
        try:
            proto = int(raw) if raw else 4
        except ValueError:
            raise SystemExit(f"FUGAL_PROTOCOL={raw!r} is not a protocol number") from None
    if proto not in menu_v4.MENU_PROTOCOLS:
        raise SystemExit(f"protocol v{proto} is not served from a menu (FUGAL_PROTOCOL / pointer)")
    return proto


def prices_path_for(head_path):
    """The price sheet a head is served with, decided by what the head declares.

    FUGAL_PRICES always wins. Otherwise a subnet head (fugal-success-v1) gets the pinned
    price table of the subnet protocol its cost_profile_id names (data/subnet/), which is
    what makes core's picks equal the subnet's (fugal/subnet.py). Any other head keeps the
    legacy sheet, exactly as before. A subnet head whose protocol is unknown is refused:
    there is no sheet it can be assumed to have been scored under."""
    if os.environ.get("FUGAL_PRICES"):
        return os.environ["FUGAL_PRICES"]
    if not os.path.exists(head_path):
        return PRICES                       # load_head reports the missing head
    from fugal import subnet
    try:
        version = subnet.protocol_of_path(head_path)
    except subnet.ParityError as e:
        raise SystemExit(f"{e}\n  Set FUGAL_PRICES to the sheet this head was built for.") from e
    except ValueError:
        return PRICES                       # invalid artifact: load_head says why
    return PRICES if version is None else subnet.serving_table_path(version)

OR_URL = "https://openrouter.ai/api/v1/chat/completions"

# The router conditions on this system prompt plus the question. The head was fit on hidden
# states produced under it, so the string is part of the trained artifact — changing it
# invalidates the head unless you retrain (see docs/HEAD_FORMAT.md).
ROUTER_SYSTEM_PROMPT = (
    "You are a routing model. Given a question, your hidden state will be used to "
    "predict which language model can best answer it. Read the question carefully.")

# House system prompt prepended to EVERY worker call. Because the product routes each message
# to a different underlying model, without a shared instruction each model answers in its own
# voice and claims its own identity ("I'm ChatGPT" / "I'm Claude") — jarring when the model
# silently changes between turns. This pins ONE identity and ONE output format across all of
# them, which is the whole point of making a router feel like a single assistant. A
# client-supplied system prompt (e.g. an agent harness like Claude Code) is APPENDED after
# this, never dropped — see compose_system().
#
# It is the SAME text the subnet sends with every protocol v3 call it scores
# (subnet_menu.SYSTEM_PROMPT_V3, pinned by hash): the subnet measured each model's odds under
# this instruction, so a different instruction would be a different call. It differs from
# the older house prompt in two ways the subnet's grading found: no "Lead with the answer,
# then supporting detail" (a reply that opens with a letter and then explains, or ends on a
# different number, was graded wrong), and a sentence making a requested answer format win.
WORKER_SYSTEM_PROMPT = subnet_menu.SYSTEM_PROMPT_V3

# Output-length budget for a worker call. The caller's max_tokens is honoured (Anthropic
# requires the field; OpenAI clients often set it) because a coding harness asking for a long
# file and silently getting 4096 tokens looks like the model truncating, not like a proxy
# ignoring the request. Clamped so one request cannot order an unbounded generation.
DEFAULT_MAX_TOKENS = 4096
MAX_MAX_TOKENS = 32000


def clamp_max_tokens(requested, model_max=None):
    """Caller's max_tokens -> a sane worker budget. Junk/absent falls back to the default.

    When *model_max* is given (from the price sheet's ``max_out``), it replaces
    the global ``MAX_MAX_TOKENS`` so the ceiling is the backend model's actual
    limit rather than an arbitrary constant.
    """
    ceiling = model_max if model_max is not None else MAX_MAX_TOKENS
    try:
        n = int(requested)
    except (TypeError, ValueError):
        return min(DEFAULT_MAX_TOKENS, ceiling)
    return max(1, min(n, ceiling)) if n > 0 else min(DEFAULT_MAX_TOKENS, ceiling)


def worker_settings(model, reasoning_by_model, max_tokens, model_max=None):
    """-> (reasoning object or None, max_tokens) for one worker call.

    A subnet head is scored on answers produced under ONE pinned OpenRouter `reasoning`
    object per model (data/subnet/models_v{N}.json: `effort`, `max_tokens` or
    `enabled`). Serving the same model without it gives answers the head was never
    scored on — the odds and the ranking describe a different worker. So the product
    sends the same object the subnet pinned.

    A `reasoning.max_tokens` budget is part of the call's max_tokens on providers that
    honour it, and the provider refuses a budget at or above max_tokens. The budget is
    therefore given room for an answer on top: at least budget + DEFAULT_MAX_TOKENS,
    within the model's ceiling. Sheets without the field (the legacy research sheet)
    change nothing."""
    r = (reasoning_by_model or {}).get(model)
    if not isinstance(r, dict) or not r:
        return None, max_tokens
    r = dict(r)
    budget = r.get("max_tokens")
    if isinstance(budget, int) and budget > 0:
        ceiling = model_max if model_max is not None else MAX_MAX_TOKENS
        max_tokens = min(max(int(max_tokens), budget + DEFAULT_MAX_TOKENS), ceiling)
        if max_tokens <= budget:            # ceiling too low to hold the pinned budget
            return None, max_tokens
    return r, max_tokens


# The subnet protocols that decided the seat on the Brier score of a head's odds, so that a
# winning head's numbers were held to being calibrated chances. Protocols 1 and 2 scored only
# WHICH model is picked; protocol 5 scores real picks on RouterArena's cost/accuracy formula
# ("Prediction odds no longer decide anything; they are only how your head picks", fugal-subnet
# MINER_GUIDE.md). A protocol this list does not name (a later one) is not assumed to be odds.
ODDS_PROTOCOLS = (3, 4)


def scores_are_odds(head_path, head) -> bool:
    """Whether a head's scores may be shown as chances ("49% chance it's right").

    A research head is fit on graded answers with a log-loss objective, so its scores are
    estimates of the chance of a correct answer. A subnet head is shaped by what the
    subnet scored when it won: protocols 1 and 2 score only WHICH model is picked, so a
    winning head's numbers order the models but were never held to being chances (a head
    of 0s and 1s wins as easily as an honest one). Protocols 3 and 4 score the numbers
    themselves (ODDS_PROTOCOLS), so they are odds. Protocol 5 scores real picks again: a v5
    head's numbers order the entries (price included, at the head's own lam) and are not
    chances; nor is any protocol this code does not know. FUGAL_SCORES_ARE_ODDS=0/1
    overrides."""
    env = os.environ.get("FUGAL_SCORES_ARE_ODDS")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no")
    if head.fmt in ("v1", "v2"):
        return True
    protocol = getattr(head, "protocol", None)
    if protocol in menu_v4.MENU_PROTOCOLS:
        return protocol in ODDS_PROTOCOLS
    from fugal import subnet
    try:
        version = subnet.protocol_of_path(head_path)
    except (ValueError, subnet.ParityError):
        return False
    return version in ODDS_PROTOCOLS


def compose_system(client_system):
    """House identity + the caller's own system prompt (if any). The house prompt leads so
    identity and format stay consistent no matter which model answers; the client's
    instructions follow and are never discarded."""
    cs = (client_system or "").strip()
    return WORKER_SYSTEM_PROMPT + ("\n\n" + cs if cs else "")


# ---- the backbone: question -> hidden state ---------------------------------
class FugalRouter:
    """Qwen3-0.6B, used only for its mean-pooled hidden state.

    The backbone's own text output is never used and no tokens are ever generated,
    which is what makes a routing decision one forward pass (~1s on a CPU core)
    instead of an LLM call.
    """

    def __init__(self, model_dir: str, dtype: str = "float32", device: str | None = None,
                 success_profile: bool = False, profile=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.success_profile = success_profile
        # A pinned profile other than the stock one (fugal/backbone_profile.py): its own
        # files, prompt and input cap, loaded with AutoModel as its embeddings were made.
        self.pinned = (profile if success_profile and profile is not None
                       and profile.profile_id != backbone_profile.STOCK.profile_id else None)
        # The dtype the backbone computes in: float32 (the profile's), or bfloat16 when
        # FUGAL_ROUTER_COMPUTE_DTYPE says so (success heads only; backbone_profile.py).
        self.compute_dtype = "float32"
        if success_profile:
            if dtype != "float32" or device not in (None, "cpu"):
                raise ValueError("success embeddings require CPU float32")
            self.compute_dtype = backbone_profile.compute_dtype()
            if self.pinned is not None:
                backbone_profile.check_backbone(model_dir, self.pinned)
            else:
                success.check_backbone(model_dir)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        if self.pinned is not None:
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(
                model_dir, dtype=getattr(torch, self.compute_dtype)).eval()
            self.device = next(self.model.parameters()).device
            return
        if success_profile and self.compute_dtype != "float32":
            dtype = self.compute_dtype
        # transformers >=5 uses dtype=, <5 uses torch_dtype= — support both
        td = getattr(torch, dtype)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=td).eval()
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=td).eval()
        if device:
            self.model.to(device)
        self.device = next(self.model.parameters()).device

    @staticmethod
    def format_transcript(messages: list[dict]) -> str:
        # raw 'role: content', NOT a chat template. The head was fit under this format.
        return "\n".join(f'{m["role"]}: {m["content"]}' for m in messages)

    def hidden(self, messages: list[dict]):
        torch = self.torch
        if self.success_profile:
            return torch.from_numpy(self.embed_questions([messages[-1]["content"]])[0])
        ids = self.tok(self.format_transcript(messages), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.model(**ids)          # backbone only; LM head unused
        return out.last_hidden_state[0].mean(dim=0)


    def embed_questions(self, questions, batch_size=8):
        if not self.success_profile:
            raise ValueError("batch embedding requires a success profile")
        if self.pinned is not None:
            return backbone_profile.embed(self.tok, self.model, questions, self.pinned, batch_size,
                                          dtype=self.compute_dtype)
        if self.compute_dtype != "float32":
            # The stock profile's rule (success_contract.embed) with a bfloat16 backbone.
            return backbone_profile.embed(self.tok, self.model.model, questions,
                                          backbone_profile.STOCK, batch_size,
                                          dtype=self.compute_dtype)
        return success.embed(self.tok, self.model.model, questions, batch_size)

    def compute(self) -> dict:
        """What the backbone computes in, and what the CPU offers (public, for /health)."""
        return backbone_profile.compute_facts(self.compute_dtype)


# ---- the OpenRouter worker call ---------------------------------------------
_RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


def or_request(model, messages, max_tokens=4096, temperature=None, timeout=180, retries=3,
               tools=None, tool_choice=None, reasoning=None, request=None):
    """One OpenRouter chat call, returning the RAW assistant message plus token usage.

    This is the full-fidelity path: `messages` is passed through verbatim (including
    role="tool" results), and `tools` is forwarded so the model can emit tool_calls.
    OpenRouter relays both to the underlying model - there is nothing to implement here,
    only fields to stop discarding.

    `temperature=None` means the field is OMITTED, so each worker keeps its provider's
    own default. A value is only ever sent when the caller actually asked for one —
    routing to a different model per message is no reason to override every model's
    sampling defaults with an opinion of ours.

    Returns (message_dict, usage_dict). The message may carry `content`, `tool_calls`,
    or both. usage is OpenRouter's block verbatim — prompt_tokens, completion_tokens and,
    with usage accounting requested, `cost`: what this call was actually charged.

    `reasoning`, when given, is OpenRouter's unified reasoning object, sent verbatim
    (worker_settings decides it from the price sheet).

    `request`, when given, is the call's pinned request fields (Fugal.worker_request: the
    upstream model id, `max_tokens`, and for a subnet head the entry's `reasoning` and,
    from protocol v3, `provider`). They are sent as they are, in place of `model` /
    `max_tokens` / `reasoning`.
    """
    import httpx
    key = os.environ.get("FUGAL_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    payload = dict(request) if request else {"model": model, "max_tokens": max_tokens}
    if reasoning and "reasoning" not in payload:
        payload["reasoning"] = dict(reasoning)
    payload.update({"messages": messages, "usage": {"include": True}})
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
    last = None
    for attempt in range(retries):
        try:
            r = httpx.post(OR_URL, timeout=timeout,
                headers={"Authorization": f"Bearer {key}"}, json=payload)
            if r.status_code in _RETRYABLE:
                last = RuntimeError(f"http {r.status_code}")
                raise last
            r.raise_for_status()
            j = r.json()
            if "choices" not in j:
                raise ValueError(str(j.get("error", j))[:200])
            return j["choices"][0]["message"] or {}, j.get("usage") or {}
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            last = e
        except RuntimeError as e:
            last = e
        except ValueError:
            raise
        if attempt < retries - 1:
            time.sleep((2 ** attempt) + random.random())
    raise last if last else RuntimeError("or_request failed")


def or_call(model, prompt, max_tokens=4096, temperature=None, timeout=180, retries=3,
            history=None, system=None, reasoning=None, request=None):
    """Text-only wrapper over or_request -> (text, usage). The tool path uses or_request
    directly. `system`, when given, is prepended as a system message (the house
    identity/format prompt for worker calls)."""
    msgs = ([{"role": "system", "content": system}] if system else []) \
        + list(history or []) + [{"role": "user", "content": prompt}]
    msg, usage = or_request(model, msgs, max_tokens=max_tokens, temperature=temperature,
                            timeout=timeout, retries=retries, reasoning=reasoning,
                            request=request)
    return (msg.get("content") or "").strip() or (msg.get("reasoning") or ""), usage


def call_cost(prices, model, usage):
    """USD for one worker call -> (cost, source).

    OpenRouter reports what it actually charged in `usage.cost` (credits, priced one to
    one in USD); that is the number the spend caps should count, so it wins whenever it is
    present. The price sheet is the fallback — an estimate from token counts — and the
    source is reported so a cost figure always says which it was. No invented rate:
    load_head refuses to start with an unpriced model, so a sheet miss here is a bug."""
    cost = usage.get("cost")
    if cost is not None:
        return float(cost), "openrouter"
    pin, pout = prices[model]
    return (int(usage.get("prompt_tokens") or 0) * pin
            + int(usage.get("completion_tokens") or 0) * pout), "sheet"


# ---- loading the trained artifact ---------------------------------------------
def load_prices(path):
    """data/models_*.json -> {model_id: (usd_per_input_token, usd_per_output_token)}.

    Also returns a second dict {model_id: max_output_tokens} when the sheet
    carries ``max_out`` (added by refresh_prices.py from OpenRouter metadata).
    Callers that need only prices can ignore the second return value.
    """
    with open(path) as f:
        rows = json.load(f)
    prices = {m["id"]: (m["in"] / 1e6, m["out"] / 1e6) for m in rows}
    max_out = {m["id"]: int(m["max_out"]) for m in rows if "max_out" in m}
    return prices, max_out


def load_reasoning(path):
    """data/models_*.json -> {model_id: reasoning object} for rows that pin one.

    The subnet's tables (data/subnet/models_v{N}.json) pin exactly one OpenRouter
    `reasoning` object per model; the legacy research sheet pins none (empty dict)."""
    with open(path) as f:
        rows = json.load(f)
    return {m["id"]: dict(m["reasoning"]) for m in rows
            if isinstance(m.get("reasoning"), dict) and m["reasoning"]}


class Head(NamedTuple):
    """What load_head returns. Everything routing conditions on, plus where it came from."""
    models: list
    W: "np.ndarray"
    b: "np.ndarray"
    mean_cost: "np.ndarray"
    lam: float
    context: str                # "standalone" | "multiturn"
    fmt: str                    # "v1" | "v2"
    backbone_revision: str      # HF commit of the Qwen3-0.6B it was fit on, or ""
    provenance: str             # free text: fit date, run id, training-code commit, or ""
    protocol: int | None = None  # subnet protocol (2, 3, 4, 5) a subnet head was fit for, else None
    menu: object = None          # protocols 4, 5: the menu_v4.Menu it is priced and called from
    mlp: object = None           # a format-2 head (fugal/head_v2.Mlp, its rows as `models`);
                                 # W and b are then None
    profile: object = None       # a success-contract head: the backbone_profile.BackboneProfile
                                 # its profile_id names (backbone, prompt, input cap); else None


def load_head(head_path, prices, models=None, router_lambda=None) -> Head:
    """The .npz head -> Head(models, W, b, mean_cost, lam, context, fmt, ...). Pure numpy.

    Two head formats (docs/HEAD_FORMAT.md), reported as fmt="v1" / "v2":
      v2 carries mean_in_tokens / mean_out_tokens — frozen MEASUREMENTS of how many
         tokens a query for each model averaged at fit time — and mean_cost is computed
         here from the CURRENT price sheet, so refresh_prices.py keeps routing honest.
      v1 carries a baked-in mean_cost, which freezes fit-time prices into every routing
         decision. Supported until a v2 head replaces it; the server banner says which
         format is loaded.

    `context` declares what transcript distribution the head was fit on ("standalone"
    questions, the default, or "multiturn"); the caller feeds the router history only
    when the head says it can use it. `backbone_revision` and `provenance` are optional
    strings that say which backbone commit the head was fit on and where it came from;
    scripts/fetch_backbone.py pins the download to the declared revision.

    lam resolution order: the router_lambda argument, then FUGAL_LAMBDA, then the
    head's trained default. A model with no entry in the price sheet is a hard error:
    inventing a rate would silently corrupt every cost report and spend cap.

    A head trained on the Fugal subnet declares its protocol through its cost profile
    (subnet.protocol_of); Head.protocol records it. Its rows are that protocol's menu
    entries, priced by the sheet prices_path_for() picks for it: the subnet's pinned table
    (a v3 entry such as `openai/gpt-6.1-sol@high` is not a model id the product sheet has).
    """
    if not os.path.exists(head_path):
        raise SystemExit(
            f"router head missing: {head_path}\n"
            f"  Expected data/router_head.npz, or set FUGAL_HEAD to your own "
            f"(format: docs/HEAD_FORMAT.md).")
    with open(head_path, "rb") as head_file:
        z = success.read_archive(head_file.read(success.MAX_BYTES + 1))
    is_success = "contract" in z
    if not is_success and ({"profile_id", "cost_profile_id"} & set(z)):
        raise ValueError("success metadata requires an explicit contract version")
    if is_success:
        success.validate_head(z)
    protocol = subnet_menu.head_protocol(z) if is_success else None
    all_models = [str(m) for m in z["models"]]

    sel = models if models is not None else os.environ.get("FUGAL_MODELS")
    if isinstance(sel, str):
        sel = [s.strip() for s in sel.split(",") if s.strip()]
    if sel:
        unknown = [m for m in sel if m not in all_models]
        if unknown:
            raise SystemExit(
                f"unknown model(s) for this head: {', '.join(unknown)}\n"
                f"  The head scores exactly these {len(all_models)}:\n    "
                + "\n    ".join(all_models)
                + "\n  Routing to a model the head was not fit on is not possible; "
                  "see docs/HEAD_FORMAT.md.")
        idx = ([i for i, m in enumerate(all_models) if m in sel] if is_success
               else [all_models.index(m) for m in sel])
    else:
        idx = list(range(len(all_models)))
    out_models = [all_models[i] for i in idx]

    unpriced = [m for m in out_models if m not in prices]
    if unpriced:
        raise SystemExit(
            f"no price for: {', '.join(unpriced)}\n"
            f"  Every routed model must be billable, or cost reports and spend caps lie.\n"
            f"  Run `python scripts/refresh_prices.py` to re-sync the sheet, or exclude "
            f"the model(s) with --models / FUGAL_MODELS.")

    fmt = success.CONTRACT if is_success else ("v2" if "mean_in_tokens" in z else "v1")
    if is_success:
        # Price sheets are explicit inputs; refreshed prices can change selection.
        subset = dict(z, models=z["models"][idx], mean_in_tokens=z["mean_in_tokens"][idx],
                      mean_out_tokens=z["mean_out_tokens"][idx])
        mean_cost = success.estimated_cost(subset, prices)
    elif fmt == "v2":
        itok, otok = z["mean_in_tokens"][idx], z["mean_out_tokens"][idx]
        pin = np.array([prices[m][0] for m in out_models])
        pout = np.array([prices[m][1] for m in out_models])
        mean_cost = itok * pin + otok * pout
    else:
        mean_cost = z["mean_cost"][idx]

    if router_lambda is not None:
        lam = float(router_lambda)
    elif os.environ.get("FUGAL_LAMBDA"):
        lam = float(os.environ["FUGAL_LAMBDA"])
    else:
        lam = float(z["lam"])
    if is_success and (not np.isfinite(lam) or lam < 0):
        raise ValueError("lambda must be finite and nonnegative")
    def text(key):
        return str(z[key]) if key in z else ""
    return Head(out_models, z["W"][idx], z["b"][idx], mean_cost, lam,
                text("context") or "standalone", fmt,
                text("backbone_revision"), text("provenance"), protocol,
                profile=backbone_profile.STOCK if is_success else None)


def load_menu(path) -> "menu_v4.Menu":
    """A v4 menu file -> menu_v4.Menu (named by the sha256 of its bytes, strictly read)."""
    try:
        with open(path, "rb") as f:
            return menu_v4.parse(f.read(menu_v4.MAX_MENU_BYTES + 1))
    except OSError as e:
        raise SystemExit(f"menu not readable: {path} ({e.strerror})") from e
    except menu_v4.MenuError as e:
        raise SystemExit(f"menu {path} refused: {e}") from e


def load_head_v4(head_path, menu, models=None, router_lambda=None, protocol=4) -> Head:
    """A protocol v4 (or v5) head on an epoch's menu -> Head (that protocol). Pure numpy.

    Rows are matched to the menu's FULL entries by id and kept in the menu's order (which
    breaks ties); a row for an id not on the menu, or for a provisional entry, is never read,
    and an entry with no row is never routed to (picks_v4.challenge_picks, the seat holder's
    published picks). mean_cost is each entry's pick cost from the menu (reported, and the
    exact Fraction is what route() compares). Protocol 4: the head's own `lam` is not read (as
    on the subnet): lambda is router_lambda, then FUGAL_LAMBDA, then the subnet's benchmark
    lambda, 1. Protocol 5: the subnet picks at the head's OWN lam (each head chooses its price
    on RouterArena's trade-off), so lambda is router_lambda, then FUGAL_LAMBDA, then the
    head's lam, which must be a finite number in (0, menu_v4.HEAD_LAM_MAX_V5].

    A head may be format 1 (W, b) or, under protocol 5, format 2 (one hidden layer:
    fugal/head_v2.py; the subnet's v0.12.0 rules): its odds are the validators' exact
    integers, and Head.mlp carries its layers with W and b None."""
    if protocol not in menu_v4.MENU_PROTOCOLS:
        raise ValueError(f"protocol v{protocol} heads are not priced from a menu")
    if not os.path.exists(head_path):
        raise SystemExit(f"router head missing: {head_path}")
    with open(head_path, "rb") as f:
        z = head_v2.load_v4(f.read(success.MAX_BYTES + 1))     # format 1 or 2
    if head_v2.is_v2(z) and protocol < 5:
        raise ValueError("a format-2 (hidden-layer) head is a protocol v5 head; protocol v4 "
                         "reads linear heads only")
    present = [(e, r) for e, r in zip(menu.ids(), menu_v4.pick_rows(z["models"], menu), strict=True)
               if r is not None]
    if not present:
        raise SystemExit(f"head {head_path} has no row for any full entry on menu {menu.hash[:16]} "
                         f"({menu.epoch_id}); it cannot route on it")
    sel = models if models is not None else os.environ.get("FUGAL_MODELS")
    if isinstance(sel, str):
        sel = [s.strip() for s in sel.split(",") if s.strip()]
    if sel:
        unknown = sorted(set(sel) - {e for e, _ in present})
        if unknown:
            raise SystemExit(f"unknown entr(y/ies) for this head on this menu: {', '.join(unknown)}")
        present = [(e, r) for e, r in present if e in sel]
    out_models = [e for e, _ in present]
    idx = [r for _, r in present]
    costs = menu.pick_costs()
    if router_lambda is not None:
        lam = float(router_lambda)
    elif os.environ.get("FUGAL_LAMBDA"):
        lam = float(os.environ["FUGAL_LAMBDA"])
    elif protocol >= 5:
        try:
            lam = float(menu_v4.head_lam_v5(z["lam"]))
        except ValueError as e:
            raise SystemExit(f"head {head_path}: {e}") from e
    else:
        lam = float(menu_v4.BENCHMARK_LAMBDA)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lambda must be finite and nonnegative")
    if head_v2.is_v2(z):
        # Format 2 (fugal/head_v2.py): the hidden layer is shared; the output rows are
        # subset exactly as W's would be.
        W, b, mlp = None, None, head_v2.mlp_of(z).rows(idx)
    else:
        W, b, mlp = z["W"][idx], z["b"][idx], None
    profile = backbone_profile.for_head(str(z["profile_id"]), str(z["backbone_revision"]))
    return Head(out_models, W, b,
                np.array([float(costs[e]) for e in out_models]), lam, "standalone",
                success.CONTRACT, str(z["backbone_revision"]), str(z["provenance"]), protocol, menu,
                mlp, profile)


def landing_record_path(head_path):
    """Where scripts/land_head.py writes a head's landing record: beside it, same stem."""
    stem = head_path[:-4] if str(head_path).endswith(".npz") else str(head_path)
    return stem + ".landed.json"


def head_identity(head_path, head) -> dict:
    """Which head is being served, built only from the loaded artifact and its landing record.

    Public (GET /health reports it so the site can say which head answers without a text
    edit at every swap): no secrets, no spend. `source` is "subnet" for a fugal-success-v1
    head and "research" for a legacy core head. A subnet head's epoch/uid/hotkey come from the
    landing record scripts/land_head.py wrote, and only when that record names this file's
    exact sha256; otherwise they are null rather than guessed."""
    import hashlib
    with open(head_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    subnet_head = head.fmt not in ("v1", "v2")
    out = {"source": "subnet" if subnet_head else "research", "head_sha256": sha,
           "format": head.fmt, "models": len(head.models),
           "backbone_revision": head.backbone_revision or None, "lambda": head.lam,
           "scores_are_odds": scores_are_odds(head_path, head)}
    if not subnet_head:
        out["profile"] = None
        out["provenance"] = head.provenance or None
        out["input_cap_tokens"] = None      # a legacy head reads the whole transcript
        return out
    from fugal import subnet
    bp = getattr(head, "profile", None) or backbone_profile.STOCK
    out["profile"] = bp.profile_id
    # What the router reads of each request (the head's own profile): the backbone and the
    # input cap, truncated on the right. Additive (2026-12-16).
    out["backbone"] = bp.model
    out["input_cap_tokens"] = bp.max_length
    if getattr(head, "protocol", None) in menu_v4.MENU_PROTOCOLS:
        out["protocol"] = head.protocol
        out["menu_hash"], out["menu_epoch"] = head.menu.hash, head.menu.epoch_id
        out["head_format"] = 2 if getattr(head, "mlp", None) is not None else 1
    else:
        try:
            out["protocol"] = subnet.protocol_of_path(head_path)
        except ValueError:
            out["protocol"] = None
    rec = {}
    try:
        with open(landing_record_path(head_path), encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        pass
    trusted = isinstance(rec, dict) and rec.get("head_sha256") == sha
    for key in ("netuid", "epoch", "uid", "hotkey", "landed_at"):
        out[key] = rec.get(key) if trusted else None
    return out


def refuse_menuless_v4(head_path):
    """A head that is only valid as a protocol v4 head cannot be served without its menu."""
    try:
        with open(head_path, "rb") as f:
            z = success.read_archive(f.read(success.MAX_BYTES + 1))
    except (OSError, ValueError):
        return                                # load_head reports it
    if "contract" not in z:
        return
    try:
        success.validate_head(z)
        return
    except ValueError:
        pass
    try:
        head_v2.validate(z) if head_v2.is_v2(z) else success.validate_head_v4(z)
    except ValueError:
        return                                # invalid either way: load_head says why
    raise SystemExit(f"{head_path} is a protocol v4 head: it is priced and called from the "
                     f"epoch's menu. Set FUGAL_MENU to the menu file (scripts/land_head.py "
                     f"prints it), or serve through FUGAL_HEAD_POINTER.")


# ---- the router: hidden state -> which model answers -------------------------
class Fugal:
    """Route once, call one model, return its answer.

    models: restrict routing to a subset of the head's model list (or set FUGAL_MODELS
        to a comma-separated list). Use this when you only hold keys for some providers.
        Each row of W is an independent logistic head, so a subset is exact, not an
        approximation — the remaining models score exactly as they would have.
    router_lambda: override the head's cost sensitivity (also FUGAL_LAMBDA). Higher =>
        trade down to cheaper workers on easy queries. None keeps the trained default.

    A head trained on the Fugal subnet (head.protocol 2 or 3) routes among that protocol's
    menu entries. Each entry is called with the subnet's pinned request fields
    (worker_request), priced with the subnet's pinned prices, and its odds are the
    subnet's: `scores_are_odds` is true for every success-contract head.

    A protocol 4 head (a menu is given: FUGAL_MENU, or the pointer's) routes among the
    entries of that published menu it has rows for, priced from the menu's pick-cost table
    and called with the entry's own request fields; the pick is the subnet's exact v4 rule
    (fugal/menu_v4.py).
    """

    protocol = None                 # set from the head in __init__
    menu = None

    def __init__(self, models=None, router_lambda=None):
        head_path, menu_path = serving_paths()
        if menu_path:
            # Protocol 4: priced, called and routed from the menu (no price sheet).
            menu = load_menu(menu_path)
            self.prices_path = f"menu {menu.hash[:16]} ({menu.epoch_id}, {menu_path})"
            self.prices, self.max_out_tokens, self.reasoning = menu.prices(), {}, {}
            self.head = load_head_v4(head_path, menu, models=models, router_lambda=router_lambda,
                                     protocol=serving_protocol())
        else:
            refuse_menuless_v4(head_path)
            self.prices_path = prices_path_for(head_path)
            self.prices, self.max_out_tokens = load_prices(self.prices_path)
            self.reasoning = load_reasoning(self.prices_path)
            self.head = load_head(head_path, self.prices, models=models, router_lambda=router_lambda)
        self.models, self.W, self.b, self.mean_cost, self.lam = self.head[:5]
        self.head_context, self.head_format = self.head.context, self.head.fmt
        self.identity = head_identity(head_path, self.head)
        self.scores_are_odds = self.identity["scores_are_odds"]
        self.protocol = self.head.protocol
        if self.protocol in menu_v4.MENU_PROTOCOLS:
            self.max_out_tokens = {}
        elif self.protocol is not None and self.protocol >= 3:
            # A v3 entry carries its own answer budget (request_for); the legacy sheet's
            # max_out does not apply to it.
            self.menu = subnet_menu.load_menu(self.protocol)
            self.max_out_tokens = {}
        # The input cap the head was fit under must be the one the operator expects
        # (FUGAL_ROUTER_MAX_INPUT_TOKENS; unset: no check). fugal/backbone_profile.py.
        profile = getattr(self.head, "profile", None)
        try:
            backbone_profile.check_cap(profile.max_length if profile is not None else None)
        except backbone_profile.ProfileError as e:
            raise SystemExit(str(e)) from None
        mdir = os.environ["FUGAL_MODEL"]
        if not os.path.isdir(mdir):
            raise SystemExit(
                f"backbone not found: {mdir}\n"
                f"  Fetch it once:  python scripts/fetch_backbone.py\n"
                f"  Or point FUGAL_MODEL at an existing Qwen3-0.6B directory.")
        try:
            self.router = (FugalRouter(mdir, success_profile=True, profile=profile)
                           if self.head_format == success.CONTRACT else FugalRouter(mdir))
        except backbone_profile.ProfileError as e:
            raise SystemExit(str(e)) from None
        # Additive (2026-12-17): the dtype the backbone runs in and the CPU's bf16 flags.
        compute = getattr(self.router, "compute", None)
        if callable(compute):
            self.identity["compute"] = compute()
        self._rlock = threading.Lock()      # torch forward is not thread-safe

    def _price(self, model, usage):
        return call_cost(self.prices, model, usage)

    # A subnet v2 harness answered within 16,384 tokens; a v3 entry carries its own budget.
    SUBNET_V2_MAX_TOKENS = 16384

    def worker_request(self, entry, max_tokens=None):
        """The upstream request fields for one routed entry (no messages).

        Subnet head: exactly the fields the subnet's harness sends for that entry
        (subnet_menu.request_for: model, max_tokens, reasoning, and from v3 the pinned
        provider order with no fallbacks). A caller's smaller max_tokens is honoured,
        because asking for less is the caller's call; it is never raised above the
        entry's own budget. Any other head: the model id and the clamped budget, as before.
        """
        if self.protocol is None or self.protocol < 3:
            # Protocols 1/2 and legacy heads: main's path, unchanged. The caller's budget
            # (clamped), plus the one reasoning object a subnet v1/v2 sheet pins per model.
            model_max = self.max_out_tokens.get(entry)
            mtok = clamp_max_tokens(max_tokens, model_max)
            reasoning, mtok = worker_settings(entry, getattr(self, "reasoning", {}), mtok,
                                              model_max)
            req = {"model": entry, "max_tokens": mtok}
            if reasoning:
                req["reasoning"] = reasoning
            return req
        if self.protocol in menu_v4.MENU_PROTOCOLS:
            req = self.head.menu.entry(entry).request()      # menu_state.request_for
        else:
            req = subnet_menu.request_for(self.protocol, entry, self.SUBNET_V2_MAX_TOKENS,
                                          menu=self.menu)
        try:
            asked = int(max_tokens)
        except (TypeError, ValueError):
            asked = 0
        if 0 < asked < req["max_tokens"]:
            req["max_tokens"] = asked
        return req

    def worker_temperature(self, temperature):
        """The temperature sent upstream. A v3 entry is called without one, as the subnet's
        harness calls it (its odds were measured at each provider's default); a caller's
        temperature still applies to protocol 1/2 and legacy heads."""
        return None if (self.protocol or 0) >= 3 else temperature

    def worker_timeout(self, request, default=180):
        """Client timeout for the upstream call: the subnet's per-effort deadline for a v3
        entry (high effort may think for many minutes), `default` otherwise."""
        return subnet_menu.call_deadline_s(request, default)

    def _charge(self, meta, model, usage):
        """Record one worker call on meta: cost, its source, token totals, the step."""
        c, src = self._price(model, usage)
        meta["cost"] += c
        meta["cost_source"] = src
        meta["input_tokens"] += int(usage.get("prompt_tokens") or 0)
        meta["output_tokens"] += int(usage.get("completion_tokens") or 0)
        meta["steps"].append({"role": "worker", "model": model, "cost": c})
        return c

    def route(self, query, history=None, with_odds=False):
        """query -> (models ranked best-first, their p_solve in the same order).
        with_odds=True adds a third list: each ranked row's odds as the subnet's
        validators compute them (head_odds: an integer in units of 1/10,000, identical on
        every host), or None for a legacy head, whose scores are not odds.
        Pass history ONLY for a head fit on multi-turn transcripts (head_context ==
        "multiturn"); the shipped head was fit on standalone questions, and feeding
        it hidden states from a distribution it never saw routes worse, silently.
        answer_iter and the server gate this on the head's own declaration."""
        if self.head_format == success.CONTRACT:
            history = None
        msgs = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                *(history or []),
                {"role": "user", "content": query}]
        with self._rlock:
            h = self.router.hidden(msgs).float().cpu().numpy()
        if self.protocol in menu_v4.MENU_PROTOCOLS:
            # The subnet's v4 pick: exact odds, Fraction pick costs from the menu, ties to
            # the first entry in the menu's order (menu_v4.ranked).
            mlp = getattr(self.head, "mlp", None)
            order = menu_v4.ranked(self.W, self.b, self.models, self.head.menu, h, lam=self.lam,
                                   mlp=mlp)
            at = {m: i for i, m in enumerate(self.models)}
            ranked = [e for e, _, _ in order]
            p = (head_v2.predictions(mlp, h) if mlp is not None
                 else success.predictions(self.W, self.b, h))[[at[e] for e in ranked]]
            return (ranked, p, [o for _, o, _ in order]) if with_odds else (ranked, p)
        if self.head_format == success.CONTRACT:
            p = success.predictions(self.W, self.b, h)
            order = success.rank(p, self.mean_cost, self.lam)
            ranked = [self.models[i] for i in order]
            if with_odds:
                return ranked, p[order], [head_odds.odds(self.W[i], self.b[i], h) for i in order]
            return ranked, p[order]
        h = h / max(np.linalg.norm(h), 1e-8)
        p = 1 / (1 + np.exp(-(self.W @ h + self.b)))
        util = p - self.lam * self.mean_cost
        order = np.argsort(-util)
        if with_odds:
            return [self.models[i] for i in order], p[order], [None] * len(order)
        return [self.models[i] for i in order], p[order]

    def answer_iter(self, query, history=None, tools=None, messages=None, system=None,
                    max_tokens=None, temperature=None, route_on=None):
        """Route once and answer, yielding one event per stage as it happens.
        The last event is {"stage":"final","content":...,"meta":...}. This is the
        single source of truth: answer() and the streaming server both consume it.
        `history` = prior {role, content} turns; the WORKER always sees it, the
        ROUTER sees it only if the head declares it was fit on multi-turn
        transcripts (head_context) — otherwise it routes on `route_on` alone.
        `route_on` = what the router reads, when it differs from the worker query:
        on a tool-loop continuation the last message is a tool RESULT, which the
        head cannot score, so the server passes the originating user turn instead.
        `system` = the caller's own system prompt; it is merged AFTER the house
        prompt (compose_system) so every model shares one identity and format."""
        # in/out token totals are accumulated alongside cost so the Anthropic-shaped
        # endpoint can report a real usage block instead of an estimate.
        sys_prompt = compose_system(system)
        meta = {"cost": 0.0, "cost_source": None, "steps": [],
                "input_tokens": 0, "output_tokens": 0}
        ranked, probs, odds = self.route(
            route_on or query,
            history=history if self.head_context == "multiturn" else None, with_odds=True)
        first = ranked[0]
        request = self.worker_request(first, max_tokens)
        timeout = self.worker_timeout(request)
        temperature = self.worker_temperature(temperature)
        meta.update(self.route_meta(ranked, probs, odds, request))
        yield {"stage": "route", "model": first, "p_solve": float(probs[0]),
               "alternatives": ranked[1:3],
               "scores_are_odds": getattr(self, "scores_are_odds", None),
               "odds": meta["odds"], "worker_model": request["model"]}

        # --- tool-calling turn --------------------------------------------------------
        # `messages` is passed through verbatim so tool results (role="tool", with their
        # tool_call_id) reach the model intact - the pipeline's usual flattening to a
        # query string destroys exactly the structure a tool loop runs on.
        if tools:
            base = messages if messages is not None else (
                list(history or []) + [{"role": "user", "content": query}])
            # House identity leads; strip any stray system turns from `base` first so the
            # merged prompt (which already contains the client's system via compose_system)
            # is the single system message rather than one of several the model may ignore.
            msgs = [{"role": "system", "content": sys_prompt}] \
                + [m for m in base if m.get("role") != "system"]
            msg, usage = or_request(first, msgs, tools=tools, temperature=temperature,
                                    request=request, timeout=timeout)
            c = self._charge(meta, first, usage)
            meta["tool_calls"] = msg.get("tool_calls") or []
            yield {"stage": "worker", "model": first, "cost": c, "cost_total": meta["cost"]}
            yield {"stage": "final", "content": (msg.get("content") or ""), "meta": meta}
            return

        reply, usage = or_call(first, query, history=history, system=sys_prompt,
                               temperature=temperature, request=request, timeout=timeout)
        c = self._charge(meta, first, usage)
        yield {"stage": "worker", "model": first, "cost": c, "cost_total": meta["cost"]}
        yield {"stage": "final", "content": reply, "meta": meta}

    def route_meta(self, ranked, probs, odds, request):
        """What a routing decision reports: the chosen entry, its odds, how it is called.
        `final_model` stays the routed row (for a v3 head an entry id such as
        `openai/gpt-6.1-sol@high`); `worker_model` is the model id sent upstream."""
        first = ranked[0]
        is_odds = getattr(self, "scores_are_odds", None)
        # `p_solve` keeps its name (clients read it) but is the head's SCORE for the chosen
        # entry: a chance of a right answer only when `scores_are_odds` is true. `odds` is
        # reported only then; a protocol 5 head's numbers order the entries and are no odds.
        return {"p_solve": float(probs[0]),
                "ranked": list(ranked[:3]),
                "final_model": first,
                "worker_model": request["model"],
                "reasoning": request.get("reasoning"),
                "protocol": self.protocol,
                "scores_are_odds": is_odds,
                "odds": (odds[0] / head_odds.ODDS_SCALE)
                if is_odds is not False and odds and odds[0] is not None else None}

    def answer(self, query, verbose=False, history=None, tools=None, messages=None,
               system=None, max_tokens=None, temperature=None, route_on=None):
        reply, meta = None, None
        for ev in self.answer_iter(query, history=history, tools=tools, messages=messages,
                                   system=system, max_tokens=max_tokens,
                                   temperature=temperature, route_on=route_on):
            if verbose and ev["stage"] == "route":
                alts = ", ".join(ev["alternatives"])
                what = "p_solve" if ev.get("scores_are_odds") is not False else "score"
                print(f"  router: {ev['model']} ({what}={ev['p_solve']:.2f}; next: {alts})")
            if ev["stage"] == "final":
                reply, meta = ev["content"], ev["meta"]
        return reply, meta
