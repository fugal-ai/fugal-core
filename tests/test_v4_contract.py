"""The success contract's protocol v4 acceptance (validate_head_v4 / load_v4).

v1-v3 acceptance (validate_head) is unchanged; tests/test_success_contract.py covers it.
No network, no backbone.
"""
import io
import unittest

import numpy as np

from fugal import success_contract as c


def v4_head(rows=3, means=False, cost_profile=False, **over):
    z = {"W": np.zeros((rows, 1024), dtype=np.float32), "b": np.zeros(rows, dtype=np.float32),
         "models": np.asarray([f"lab/m{i}@high" for i in range(rows)]),
         "contract": np.asarray(c.CONTRACT), "profile_id": np.asarray(c.PROFILE_ID),
         "backbone_revision": np.asarray(c.REVISION), "provenance": np.asarray("test-only"),
         "lam": np.asarray(1.0)}
    if means:
        z["mean_in_tokens"] = np.full(rows, 100.0)
        z["mean_out_tokens"] = np.full(rows, 50.0)
    if cost_profile:
        z["cost_profile_id"] = np.asarray("a" * 64)
    z.update(over)
    return z


def npz(z):
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


class V4Acceptance(unittest.TestCase):
    def test_a_head_without_means_or_cost_profile_is_a_v4_head_not_a_v3_one(self):
        z = v4_head()
        self.assertIs(c.validate_head_v4(z), z)
        self.assertIsNotNone(c.load_v4(npz(z)))
        with self.assertRaises(ValueError):
            c.validate_head(z)                  # v1-v3 acceptance unchanged: means required

    def test_optional_fields_are_checked_as_today_when_present(self):
        c.validate_head_v4(v4_head(means=True, cost_profile=True))
        for bad in ({"cost_profile_id": np.asarray("A" * 64)},
                    {"cost_profile_id": np.asarray("a" * 63)},
                    {"mean_in_tokens": np.full(3, -1.0), "mean_out_tokens": np.ones(3)},
                    {"mean_in_tokens": np.ones(2), "mean_out_tokens": np.ones(3)},
                    {"mean_in_tokens": np.array([1.0, np.nan, 1.0])}):
            with self.subTest(sorted(bad)), self.assertRaises(ValueError):
                c.validate_head_v4(v4_head(means=True, **bad))

    def test_every_head_valid_today_is_a_valid_v4_head(self):
        manifest = {"version": "fugal-token-statistics-v1", "profile_id": c.PROFILE_ID,
                    "status": "synthetic-test-only", "sources": ["x"], "worker_profile": "mock",
                    "models": [{"id": "a/b", "samples": 1, "mean_in_tokens": 1., "mean_out_tokens": 1.}]}
        z = c.make_head(np.zeros((1, 1024)), np.zeros(1), ["a/b"], manifest, "test-only")
        c.validate_head_v4(z)

    def test_up_to_72_rows(self):
        c.validate_head_v4(v4_head(rows=72))
        with self.assertRaises(ValueError):
            c.validate_head(v4_head(rows=72, means=True, cost_profile=True))   # v3 cap is 64
        for rows in (0, 73):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                c.validate_head_v4(v4_head(rows=rows))

    def test_required_fields_pins_and_unknown_fields(self):
        for drop in sorted(c.V4_REQUIRED):
            z = v4_head()
            del z[drop]
            with self.subTest(drop=drop), self.assertRaises(ValueError):
                c.validate_head_v4(z)
        for key, value in (("contract", "fugal-success-v2"), ("profile_id", "f" * 64),
                           ("backbone_revision", "0" * 40), ("provenance", "  ")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.validate_head_v4(v4_head(**{key: np.asarray(value)}))
        with self.assertRaises(ValueError):
            c.validate_head_v4(v4_head(context=np.asarray("standalone")))

    def test_shapes_values_ids_and_parameter_bound(self):
        bad = [{"W": np.zeros((3, 1023))}, {"b": np.zeros(2)}, {"lam": np.asarray(-1.0)},
               {"lam": np.asarray(np.inf)}, {"W": np.full((3, 1024), np.nan)},
               {"W": np.full((3, 1024), 1.5e6)}, {"b": np.array([0, 0, -2e6])},
               {"models": np.asarray(["a", "a", "b"])}, {"models": np.asarray(["a", " ", "b"])},
               {"models": np.asarray(["a", "b", "x" * 257])}, {"models": np.asarray([[1, 2, 3]])}]
        for over in bad:
            with self.subTest(sorted(over)), self.assertRaises(ValueError):
                c.validate_head_v4(v4_head(**over))
        c.validate_head_v4(v4_head(W=np.full((3, 1024), 1e6), b=np.full(3, -1e6)))

    def test_byte_bounds_and_no_pickle_are_todays(self):
        with self.assertRaises(ValueError):
            c.load_v4(b"x" * (c.MAX_BYTES + 1))
        z = v4_head()
        z["models"] = np.asarray(["a", "b", "c"], dtype=object)
        with self.assertRaises(ValueError):
            c.load_v4(npz(z))


if __name__ == "__main__":
    unittest.main()
