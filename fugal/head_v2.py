# Fugal — Apache-2.0. See NOTICE.
"""Head format 2: a router head with one hidden layer, read and evaluated exactly as the
subnet's validators evaluate it (fugal-subnet v0.12.0, `fugal_subnet/head_v2.py`; rules in
its docs/INVARIANTS.md, "v0.12.0: head format 2", and docs/decisions/HIDDEN_LAYER_HEAD.md).

A protocol v5 head is either format 1 (`W` (rows, 1024), `b` (rows,): success_contract's
validate_head_v4, unchanged) or format 2, which carries in place of `W, b`:

    head_format   the integer scalar 2
    W1 (H, 1024)  first layer, 1 <= H <= HIDDEN_MAX (128 from protocol v5.3)
    b1 (H,)       first-layer bias
    W2 (rows, H)  output layer, one row per menu entry (keyed by `models`, as W's rows)
    b2 (rows,)    output bias

and every other field exactly as format 1 (`models`, `contract`, `profile_id`,
`backbone_revision`, `provenance`, `lam`; the optional token means and cost profile). Each
row of W1 and W2 has an L2 norm of at most ROW_NORM_CAP_HIDDEN (3); a head over it is
refused, as every validator refuses it.

THE ODDS (identical, integer for integer, to the subnet's `head_v2.forward`, which returns
the exact path's integers by construction):

    1. u_j = fsum(W1_ji * h_i, b1_j): exact elementwise products of the stored values, the
       sum `math.fsum` (correctly rounded, independent of order). No BLAS.
    2. rn32(u_j): u_j rounded to IEEE binary32, round-to-nearest-even, subnormals kept
       (`struct.pack('<f')`; checked against pinned cases before first use).
    3. a_j = max(rn32(u_j), +0) (ReLU).
    4. z_m = fsum(W2_mj * a_j, b2_m); the odds are head_odds' pinned threshold table.

The pick is unchanged: menu_v4's exact rule on each entry's pick cost at the head's own lam.

The product routes one question at a time, so only the exact path is ported (the subnet's
fast path is an optimisation that returns the same integers). Rows are independent in the
output layer, so subsetting rows (FUGAL_MODELS, or the menu's entries) is exact here too.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from fugal import backbone_profile
from fugal import head_odds
from fugal import success_contract as success

HEAD_FORMAT = 2
HIDDEN_MAX = 128                        # head_v2.HIDDEN_MAX_V5_3 (v5.1.1..v5.2: 64)
DIM = 1024                              # the pinned embedding's width
# fugal-subnet config.HEAD_ROW_NORM_CAP_LINEAR / _HIDDEN (exact rationals). Validators
# refuse a linear head over the linear cap from protocol v5.1.1's block; the product keeps
# reading linear heads exactly as before (a served champion was already verified), and
# applies the hidden cap, because a format-2 head exists only under those rules.
ROW_NORM_CAP_LINEAR = Fraction(10)
ROW_NORM_CAP_HIDDEN = Fraction(3)
V2_REQUIRED = frozenset({"W1", "b1", "W2", "b2", "head_format", "models", "contract",
                         "profile_id", "backbone_revision", "provenance", "lam"})
V2_PARAMS = ("W1", "b1", "W2", "b2")


def is_v2(z) -> bool:
    """Whether a head's arrays declare format 2 (a `head_format` member)."""
    return "head_format" in z


# ---- binary32 rounding -------------------------------------------------------------------
def round_f32(x: float) -> float:
    """x rounded to IEEE-754 binary32, round-to-nearest, ties to even, subnormals kept."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


_ROUNDING_CASES = (                     # head_v2._ROUNDING_CASES, verbatim
    (1.0 + 2.0 ** -24, 1.0),
    (1.0 + 3 * 2.0 ** -24, 1.0 + 2.0 ** -22),
    (1.0 + 2.0 ** -24 + 2.0 ** -40, 1.0 + 2.0 ** -23),
    (2.0 ** -149, 2.0 ** -149),
    (2.0 ** -150, 0.0),
    (3 * 2.0 ** -150, 2.0 ** -148),
    (1e-40, 9.99994610111476e-41),
    (-(1.0 + 2.0 ** -24), -1.0),
    (16777217.0, 16777216.0),
    (0.1, 0.10000000149011612),
)
_ROUNDING_OK = False


def check_rounding() -> None:
    """Refuse to evaluate a hidden layer on a host whose binary32 conversion is not IEEE
    round-to-nearest-even with subnormals: its odds would differ from the validators'."""
    global _ROUNDING_OK
    if _ROUNDING_OK:
        return
    got = [round_f32(x) for x, _ in _ROUNDING_CASES]
    if got != [want for _, want in _ROUNDING_CASES]:
        raise RuntimeError("head_v2: this host's binary32 rounding is not IEEE-754 "
                           "round-to-nearest-even with subnormals")
    _ROUNDING_OK = True


# ---- row-norm caps -----------------------------------------------------------------------
def row_over_cap(A, cap) -> int | None:
    """The index of the first row of `A` whose L2 norm exceeds `cap`, or None. Exact
    (head_v2.row_over_cap): a float64 sum of squares decides only with a 2^-30 relative
    margin; every other row is summed in Fractions."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim == 1:
        A = A[None, :]
    cap2 = Fraction(cap) ** 2
    rel, tiny = Fraction(1, 2 ** 30), Fraction(1, 2 ** 900)
    with np.errstate(over="ignore", invalid="ignore"):
        s = np.einsum("ij,ij->i", A, A)
    for i, v in enumerate(s.tolist()):
        if math.isfinite(v):
            f = Fraction(v)
            if f * (1 + rel) + tiny < cap2:
                continue
            if f * (1 - rel) - tiny > cap2:
                return i
        if sum((Fraction(x) ** 2 for x in A[i].tolist()), Fraction(0)) > cap2:
            return i
    return None


# ---- the head ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Mlp:
    """A format-2 head's layers as stored (float32 or float64 arrays)."""
    W1: np.ndarray        # (H, 1024)
    b1: np.ndarray        # (H,)
    W2: np.ndarray        # (rows, H)
    b2: np.ndarray        # (rows,)

    @property
    def hidden(self) -> int:
        return int(self.W1.shape[0])

    def rows(self, idx) -> "Mlp":
        """The same head with only output rows `idx` (exact: rows are independent)."""
        idx = list(idx)
        return Mlp(self.W1, self.b1, self.W2[idx], self.b2[idx])


def mlp_of(z) -> Mlp:
    return Mlp(W1=z["W1"], b1=z["b1"], W2=z["W2"], b2=z["b2"])


def _check_common(z) -> int:
    """The fields format 1 and 2 share, checked as success_contract.validate_head_v4 checks
    them (and the subnet's head_eval._check_common_v4). Returns the number of rows."""
    if success.scalar(z, "contract") != success.CONTRACT:
        raise ValueError("unsupported contract")
    # The stock profile, or the pinned one (fugal/backbone_profile.py, FUGAL_BACKBONE_PROFILE)
    # when the head names exactly that; "unsupported profile_id" otherwise.
    backbone_profile.for_head(success.scalar(z, "profile_id"),
                              success.scalar(z, "backbone_revision"))
    if not success.scalar(z, "provenance").strip():
        raise ValueError("missing provenance")
    if "cost_profile_id" in z:
        cpid = success.scalar(z, "cost_profile_id")
        if len(cpid) != 64 or any(ch not in "0123456789abcdef" for ch in cpid):
            raise ValueError("invalid cost profile identity")
    models = z["models"]
    if models.ndim != 1 or models.dtype.kind != "U" or not 1 <= len(models) <= success.V4_MAX_ROWS:
        raise ValueError(f"a v4 head carries 1 to {success.V4_MAX_ROWS} rows, keyed by entry id")
    ids = models.tolist()
    if len(set(ids)) != len(ids) or any(not m.strip() or len(m) > 256 for m in ids):
        raise ValueError("row ids must be unique, nonempty and bounded")
    n = len(ids)
    for key, shape in (("lam", ()), ("mean_in_tokens", (n,)), ("mean_out_tokens", (n,))):
        if key not in z:
            continue
        a = z[key]
        if a.shape != shape or a.dtype.kind not in "fi" or not np.isfinite(a).all():
            raise ValueError(f"invalid {key}")
        if (a < 0).any():
            raise ValueError(f"negative {key}")
    return n


def validate(z) -> dict:
    """A format-2 head's arrays, or ValueError: the subnet's head_eval._validate_head_v2
    (fields; never W or b) and head_v2.validate (shapes, <f4/<f8, finite, bounded, capped)."""
    fields = set(z)
    allowed = V2_REQUIRED | success.V4_OPTIONAL
    if {"W", "b"} & fields:
        raise ValueError("a head carries either W, b (format 1) or W1, b1, W2, b2 "
                         "(head_format 2), never both")
    if not V2_REQUIRED <= fields or fields - allowed:
        raise ValueError("unsupported head fields: "
                         f"{sorted((V2_REQUIRED - fields) | (fields - allowed))}")
    n = _check_common(z)
    hf = z["head_format"]
    if hf.shape != () or hf.dtype.kind not in "iu" or int(hf) != HEAD_FORMAT:
        raise ValueError(f"head_format must be the integer {HEAD_FORMAT}")
    W1 = z["W1"]
    if W1.ndim != 2 or not 1 <= W1.shape[0] <= HIDDEN_MAX or W1.shape[1] != DIM:
        raise ValueError(f"W1 must be (H, {DIM}) with 1 <= H <= {HIDDEN_MAX}")
    H = int(W1.shape[0])
    shapes = {"W1": (H, DIM), "b1": (H,), "W2": (n, H), "b2": (n,)}
    for key in V2_PARAMS:
        a = z[key]
        if np.dtype(a.dtype).str not in success.V4_PARAM_DTYPES:
            raise ValueError(f"{key} must be little-endian float32 or float64, not "
                             f"{np.dtype(a.dtype).str}")
        if a.shape != shapes[key]:
            raise ValueError(f"{key} must have shape {shapes[key]}, not {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"head {key} holds a value that is not finite")
        if a.size and float(np.abs(a).max()) > head_odds.HEAD_MAX_ABS_PARAM:
            raise ValueError(f"head {key} holds a value larger than "
                             f"{head_odds.HEAD_MAX_ABS_PARAM:g} in magnitude")
    for key in ("W1", "W2"):
        i = row_over_cap(z[key], ROW_NORM_CAP_HIDDEN)
        if i is not None:
            raise ValueError(f"head {key} row {i} has an L2 norm above the cap "
                             f"{ROW_NORM_CAP_HIDDEN} (head_v2 row-norm caps)")
    return z


def load_v4(data) -> dict:
    """A protocol v4/v5 head's arrays from raw .npz bytes, either format: format 1 exactly as
    success_contract.load_v4 (unchanged), format 2 by `validate`. ValueError otherwise."""
    try:
        arrays = success.read_archive(data)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 - miner bytes: a refusal with its reason
        raise ValueError(f"Head is not a readable .npz archive ({type(e).__name__}: {e})") from e
    return validate(arrays) if is_v2(arrays) else success.validate_head_v4(arrays)


def shape_text(z) -> str:
    """How a loaded head's layers read in a log line."""
    if is_v2(z):
        return f"format 2: W1 {z['W1'].shape}, W2 {z['W2'].shape}"
    return f"W {z['W'].shape}"


# ---- the exact forward pass ----------------------------------------------------------------
def _unit(w_row, bias, h) -> float:
    r = round_f32(math.fsum([*(w_row * h).tolist(), float(bias)]))
    return r if r > 0.0 else 0.0


def activations(mlp: Mlp, hidden) -> np.ndarray:
    """a = relu(rn32(fsum(W1_j * h, b1_j))) for every hidden unit j, exactly (float64
    array of binary32 values)."""
    check_rounding()
    W1 = np.asarray(mlp.W1, dtype=np.float64)
    h = np.asarray(hidden, dtype=np.float64).reshape(-1)
    if h.shape != (W1.shape[1],):
        raise ValueError(f"embedding {h.shape} does not align with W1 {W1.shape}")
    b1 = np.asarray(mlp.b1, dtype=np.float64)
    return np.array([_unit(W1[j], b1[j], h) for j in range(W1.shape[0])], dtype=np.float64)


def logit(mlp: Mlp, row: int, a) -> float:
    """z_m = fsum(W2_m * a, b2_m) on exact activations `a`."""
    w = np.asarray(mlp.W2[row], dtype=np.float64)
    return math.fsum([*(w * np.asarray(a, dtype=np.float64)).tolist(), float(mlp.b2[row])])


def odds(mlp: Mlp, row: int, a) -> int:
    """Row `row`'s exact integer odds on a question whose activations are `a`."""
    return head_odds.odds_of_logit(logit(mlp, row, a))


def predictions(mlp: Mlp, hidden) -> np.ndarray:
    """p_solve per row for one question (a float64 sigmoid of the exact logits): what the
    route reports; the pick reads the integer odds, never this."""
    a = activations(mlp, hidden)
    z = np.array([logit(mlp, r, a) for r in range(mlp.W2.shape[0])], dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def odds_matrix(mlp: Mlp, hidden, rows) -> np.ndarray:
    """(questions, len(rows)) int16: the exact odds of every question for every head row in
    `rows` (the subnet's head_v2.forward, whose integers are this path's by construction)."""
    H = np.asarray(hidden)
    if H.ndim != 2:
        raise ValueError(f"embeddings {H.shape} are not one row per question")
    rows = [int(r) for r in rows]
    out = np.empty((H.shape[0], len(rows)), dtype=np.int16)
    for q in range(H.shape[0]):
        a = activations(mlp, H[q])
        for j, r in enumerate(rows):
            out[q, j] = odds(mlp, r, a)
    return out
