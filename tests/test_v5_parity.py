"""Champion-follower parity on protocol v5.1 exams: why it failed on finney, and the fix.

On 2026-12-04/05 the follower refused every new seat holder: "parity FAILED" (60/61, 66/72,
63/66, 53/54 picks equal) or "the menu does not price the entries as the reveal's
exam_costs_v5". Recorded from live data (tests/fixtures/v5/parity_2026-12.json,
scripts/make_v5_parity_fixture.py: no head bytes, no embeddings, only the numbers involved),
both were different INPUTS, not noise and not a different head:

- the exam was picked on the NEXT epoch's menu (fugal-subnet v5_epoch.spec_menu_epoch, from
  v5.1.1), and the follower used the reveal's own;
- every pick the box got wrong was of a question the exam asked with its options remixed
  (v5.1), whose text is not the pool's route_text that the box embedded. On the root's
  published exam embeddings every pick of every reveal is equal.

The fix reads the exam's own menu and the root's exam embeddings (exact parity on every exam
question), and checks this host's backbone on the questions it can embed, allowing a pick
that differs only as a near-tie of at most subnet.NEAR_TIE_UNITS odds steps.

No network, no backbone: the end-to-end cases use the synthetic v5 fixtures with a v5.1
spec (emb + remix) and a fake bucket.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts", REPO / "verify", Path(__file__).parent):
    sys.path.insert(0, str(p))

import test_follow_champion as TF  # noqa: E402
import v5_reveals as R5  # noqa: E402
from fake_store import FakeStore  # noqa: E402

from fugal import head_odds, menu_v4, reveal_v5, subnet  # noqa: E402

REAL = json.loads((REPO / "tests" / "fixtures" / "v5" / "parity_2026-12.json").read_text())
C = R5.CASES
HOLDER = R5.HASH["holder"]
SPEC_EPOCH = json.loads(R5.build()[0]["exam_spec_v5"]["spec"])["epoch"]


class RealFinney(unittest.TestCase):
    """What the recorded finney data shows (e00026788-e00026812)."""

    def test_the_exam_is_picked_on_the_next_epochs_menu(self):
        rows = REAL["menus"]
        self.assertGreaterEqual(len(rows), 20)
        for m in rows:
            with self.subTest(epoch=m["epoch"]):
                self.assertEqual(m["spec_epoch"], m["epoch"] + 2)
                self.assertEqual(reveal_v5.spec_menu_epoch(m["spec_epoch"]), m["epoch"] + 1)
                self.assertTrue(m["next_menu_prices_the_exam"])
        # The reveal's own menu (what the follower used) priced 8 of these exams otherwise:
        # those were the "does not price the entries" refusals.
        self.assertEqual(sum(not m["own_menu_prices_the_exam"] for m in rows), 8)

    def test_on_the_roots_rows_every_pick_is_equal(self):
        for r in REAL["reveals"]:
            with self.subTest(epoch=r["epoch"]):
                self.assertEqual(r["picks_equal_on_root_rows"], r["exam_questions"])

    def test_every_pick_the_box_got_wrong_was_a_remixed_question(self):
        wrong = [w for r in REAL["reveals"] for w in r["box_wrong"]]
        self.assertEqual(len(wrong), 16)
        self.assertTrue(all(w["remixed"] for w in wrong))
        # The counts the follower logged: 58/62, 63/66, 66/72, 60/61, 49/49, 53/54, 67/68, 56/56.
        self.assertEqual([(r["box_picks_equal"], r["box_checked"]) for r in REAL["reveals"]],
                         [(58, 62), (63, 66), (66, 72), (60, 61), (49, 49), (53, 54), (67, 68), (56, 56)])
        # A remixed question's text differs, so its rows do: far beyond any noise.
        self.assertGreater(min(w["box_rows_max_abs_diff"] for w in wrong), 2e-4)

    def test_the_noise_on_the_same_text_bounds_a_flip_to_two_steps(self):
        noise = REAL["unremixed_noise"]
        self.assertGreaterEqual(noise["questions"], 200)
        self.assertLess(noise["max_abs_diff"], 1e-6)
        t = head_odds.thresholds()
        min_gap = min(b - a for a, b in zip(t[:-1], t[1:], strict=True))
        # A logit moved by less than half the smallest threshold gap crosses at most one
        # threshold: each entry's odds move at most one step, so a pick can only flip between
        # two entries within two steps. That is NEAR_TIE_UNITS.
        self.assertLess(noise["max_logit_diff"] * 2, min_gap)
        self.assertGreater(min_gap / noise["max_logit_diff"], 400)       # the safety factor
        self.assertEqual(subnet.NEAR_TIE_UNITS, 2)

    def test_near_tie_decisions_on_the_real_scores(self):
        seen = {"tolerated": 0, "refused": 0}
        for r in REAL["reveals"]:
            for w in r["box_wrong"]:
                root = {k: Fraction(v) for k, v in w["root_utilities"].items()}
                steps = subnet.near_tie_steps(root, w["published"], w["box"])
                self.assertIsNotNone(steps)
                seen["tolerated" if steps <= subnet.NEAR_TIE_UNITS else "refused"] += 1
                if w["question_id"] == "arena_Ethics_5f0524bffe2a78b0":
                    self.assertAlmostEqual(steps, 47, places=3)         # never a near-tie
                # On the box's rows the box's pick was the better one, as it must be.
                box = {k: Fraction(v) for k, v in w["box_utilities"].items()}
                self.assertGreaterEqual(box[w["box"]], box[w["published"]])
        # 4 within two steps (0, 1, 1 and 2 steps); a gap of 2 steps plus a price difference
        # (2.00002) is not, as one step of noise on each entry cannot close it.
        self.assertEqual(seen, {"tolerated": 4, "refused": 12})
        # A pick that is not the root's better one is not a near-tie of it.
        self.assertIsNone(subnet.near_tie_steps({"a": Fraction(1), "b": Fraction(2)}, "a", "b"))
        self.assertIsNone(subnet.near_tie_steps({"a": Fraction(1)}, "a", "b"))


def parity(n, own_n, tolerated=0, mismatches=0, emb="e" * 64):
    p = subnet.Parity("e00026811", None, 5, n, emb_sha256=emb, own_n=own_n)
    p.tolerated = [{"question_id": f"t{i}", "root_margin_steps": 1.0} for i in range(tolerated)]
    p.mismatches = [{"question_id": f"m{i}"} for i in range(mismatches)]
    return p


class Verdict(unittest.TestCase):
    """subnet.parity_verdict at the sizes seen on finney (e00026809-11: 113, 109, 102 exam
    questions; 30, 30, 27 the box could embed itself)."""

    def test_exact_parity_passes(self):
        self.assertIsNone(subnet.parity_verdict([parity(113, 30), parity(109, 30), parity(102, 27)]))

    def test_a_near_tie_within_tolerance_passes_and_is_counted(self):
        res = [parity(113, 30, tolerated=1), parity(109, 30), parity(102, 27)]
        self.assertIsNone(subnet.parity_verdict(res))                # 1 <= 2% of 87
        self.assertEqual(sum(len(r.tolerated) for r in res), 1)

    def test_a_mismatch_outside_tolerance_refuses(self):
        why = subnet.parity_verdict([parity(113, 30, mismatches=1), parity(109, 30)])
        self.assertIn("parity FAILED", why)

    def test_too_many_near_ties_refuse(self):
        why = subnet.parity_verdict([parity(113, 30, tolerated=2), parity(109, 30), parity(102, 27)])
        self.assertIn("near-tie", why)
        # Under 50 own-row questions not even one is allowed.
        self.assertIn("near-tie", subnet.parity_verdict([parity(113, 30, tolerated=1)]))

    def test_too_few_questions_refuse(self):
        # Too few is "not yet" (a later reveal adds questions), not a refusal of the head.
        for why, text in ((subnet.parity_verdict([parity(40, 30)]), "at least 50"),
                          (subnet.parity_verdict([parity(113, 10)]), "embed itself")):
            self.assertIn(text, why)
            self.assertIsInstance(why, subnet.ShortOf)
        self.assertIsNotNone(subnet.parity_verdict([]))
        self.assertNotIsInstance(subnet.parity_verdict([parity(113, 30, mismatches=1)]), subnet.ShortOf)

    def test_a_spec_without_exam_embeddings_is_held_to_exact_picks_only(self):
        self.assertIsNone(subnet.parity_verdict([parity(80, 0, emb=None)]))


# ---- end to end on a synthetic v5.1 exam -----------------------------------------------------
REMIXED = [R5.QIDS[i] for i in (1, 4, 7, 30, 61)]


def emb_bytes(rows=None):
    """The root's exam embeddings artifact (fugal-subnet epoch_embeddings.encode)."""
    h = np.ascontiguousarray(np.asarray(R5.H if rows is None else rows, dtype="<f4"))
    header = json.dumps({"format": reveal_v5.EMB_FORMAT, "qids": list(R5.QIDS),
                         "dim": reveal_v5.EMB_DIM, "dtype": "<f4"},
                        sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return header.encode("ascii") + b"\n" + h.tobytes(order="C")


def v51(r, data=None):
    """A v5 reveal made v5.1: its spec names the exam embeddings and the remixed questions."""
    doc = json.loads(r["exam_spec_v5"]["spec"])
    doc["emb"] = hashlib.sha256(data or emb_bytes()).hexdigest()
    doc["remix"] = [[q, [1, 0]] for q in REMIXED]
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    r["exam_spec_v5"].update(spec=text, spec_hash=hashlib.sha256(text.encode()).hexdigest())
    return r


def host_embed(overrides=None):
    """This host's backbone: the fixture rows, except `overrides` {question index: row}; a
    remixed question is never asked for (its text is not the pool's)."""
    overrides = overrides or {}

    def embed(texts):
        out = []
        for t in texts:
            i = int(t.rsplit("v5q", 1)[1])
            if R5.QIDS[i] in REMIXED:
                raise AssertionError(f"a remixed question was embedded: {t}")
            out.append(overrides.get(i, R5.H[i]))
        return np.stack(out)
    return embed


def flipped_row(q, max_t=0.99e-4):
    """A row within the subnet's agreement rule of the root's row of question q (every element
    within 1e-4) on which the holder picks its runner-up: (row, root margin in steps). Moves
    every element by t toward the runner-up (the sign of its row minus the pick's)."""
    rows, W, b, _ = R5.HEADS["holder"]
    lam = Fraction(C["heads"]["holder"]["lam"])
    order = menu_v4.ranked(W, b, rows, R5.MENU, R5.H[q], lam=lam)
    first, second = order[0][0], order[1][0]
    at = {m: i for i, m in enumerate(rows)}
    d = np.sign(W[at[second]] - W[at[first]])
    for t in np.geomspace(1e-9, max_t, 400):
        h = (R5.H[q].astype(np.float64) + t * d).astype(np.float32)
        if menu_v4.ranked(W, b, rows, R5.MENU, h, lam=lam)[0][0] == second:
            return h, float((order[0][2] - order[1][2]) * head_odds.ODDS_SCALE)
    raise AssertionError(f"no flip within {max_t}")


def holder_pick_counts():
    from collections import Counter
    return Counter(p for p in C["picks"][HOLDER] if p)


def repriced_next_menu():
    """The menu of epoch E+1 with the holder's most picked entry 100x dearer (as a refresh
    reprices an entry on finney): a menu the reveal of E does not run on."""
    doc = json.loads(R5.MENU.raw)
    doc["epoch"] = R5.MENU.epoch + 1
    top = holder_pick_counts().most_common(1)[0][0]
    for e in doc["entries"]:
        if e["id"] == top:
            e["price_in"] *= 100
            e["price_out"] *= 100
    return menu_v4.parse(menu_v4.canonical(doc))


def root_rows():
    """The root's exam rows: a remixed question's row is another text's (here another
    question's row), every other row the pool text's."""
    rows = np.array(R5.H, dtype=np.float32, copy=True)
    for q in REMIXED:
        i = R5.QIDS.index(q)
        rows[i] = R5.H[(i + 40) % len(R5.QIDS)]
    return rows


def set_exam(r, menu, rows):
    """The spec's picks (every contender's) and exam costs as the subnet makes them on `menu`
    and `rows` (exam_v5.exam_picks: the v4 pick at the head's own lam)."""
    doc = json.loads(r["exam_spec_v5"]["spec"])
    for name, h in R5.HASH.items():
        if h in doc["picks"]:
            hrows, W, b, _ = R5.HEADS[name]
            lam = Fraction(C["heads"][name]["lam"])
            doc["picks"][h] = [p or "" for p in menu_v4.picks_and_odds(W, b, hrows, menu, rows, lam=lam)[1]]
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    r["exam_spec_v5"].update(spec=text, spec_hash=hashlib.sha256(text.encode()).hexdigest())
    r["exam_costs_v5"]["costs"] = reveal_v5.menu_costs_nd(menu)


class LandBase(unittest.TestCase):
    def setUp(self):
        import land_head
        self.land_head = land_head
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.store = FakeStore()
        self.pool = R5.pool_file(self.d / "pool.json")

    def tearDown(self):
        self.tmp.cleanup()

    def publish(self, data=None, store_emb=True, publish_next=True, store_next_menu=True,
                reprice=False, remix_rows=False):
        """Reveal E (v5.1 spec) in a file, reveal E+1 in the bucket. `reprice`: E+1 runs on a
        menu priced otherwise than E's (as on finney) and the exam was picked on it;
        `remix_rows`: the root's rows of the remixed questions are not the pool-text rows
        (another text). In both cases the spec's picks are the subnet's on those inputs."""
        r, src = R5.build("hold")
        nxt, nsrc = R5.build("hold", eid=menu_v4.epoch_id(R5.MENU.epoch + 1))
        menu = R5.MENU
        if reprice:
            menu = repriced_next_menu()
            nxt["menu"] = {"epoch": menu.epoch_id, "hash": menu.hash,
                           "source": {"epoch": menu.epoch_id, "hash": menu.hash}}
            nsrc = menu.raw
        rows = root_rows() if remix_rows else None
        if reprice or remix_rows:
            data = emb_bytes(rows)
            set_exam(r, menu, R5.H if rows is None else rows)
        v51(r, data)
        (self.d / "head.npz").write_bytes(R5.HEADS["holder"][3])
        (self.d / "reveal.json").write_text(json.dumps(r))
        self.reveal = r
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)
        if store_next_menu:
            self.store.put(menu_v4.menu_key(70, hashlib.sha256(nsrc).hexdigest()), nsrc)
        if publish_next:                         # in the bucket only: fetched by SpecInputs
            self.store.put(f"70/{nxt['epoch_id']}/reveal.json", json.dumps(nxt).encode())
        if store_emb:
            self.store.put(reveal_v5.emb_key(70, SPEC_EPOCH), data or emb_bytes())

    def land(self, embed, *extra, cache=""):
        argv = [str(self.d / "head.npz"), "--sha256", HOLDER, "--reveal", str(self.d / "reveal.json"),
                "--protocol", "5", "--out-dir", str(self.d / "heads"), "--cache", cache,
                "--menu-cache", str(self.d / "menus"), "--pool", self.pool, *extra]
        menus = menu_v4.MenuStore(str(self.d / "menus"), bucket="fugal-reveals", opener=self.store.opener)
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FUGAL_V5_POOL", None)
            code = self.land_head.main(argv, embed=embed, menus=menus)
        return code, out.getvalue()

    def record(self):
        return json.loads((self.d / "heads" / f"{HOLDER}.landed.json").read_text())


class EndToEnd(LandBase):
    def test_exact_parity_on_the_roots_rows_lands(self):
        self.publish()
        code, out = self.land(host_embed())
        self.assertEqual(code, 0, out)
        p = self.record()["parity"][0]
        self.assertEqual((p["questions"], p["equal"], p["own_questions"], p["near_ties"]),
                         (C["n"], C["n"], C["n"] - len(REMIXED), []))
        self.assertEqual(p["exam_embeddings"], hashlib.sha256(emb_bytes()).hexdigest())
        self.assertIn("0 near-tie(s) tolerated", out)
        # The next reveal (whose menu the exam was picked on) was read from the bucket.
        self.assertTrue(any(u.endswith(f"70/{menu_v4.epoch_id(R5.MENU.epoch + 1)}/reveal.json")
                            for u in self.store.requests))

    def test_a_near_tie_on_this_hosts_rows_lands_and_is_counted(self):
        row, steps = flipped_row(18)
        self.assertLessEqual(steps, subnet.NEAR_TIE_UNITS)
        self.publish()
        code, out = self.land(host_embed({18: row}), "--near-tie-share", "0.02")
        self.assertEqual(code, 0, out)
        p = self.record()["parity"][0]
        self.assertEqual([t["question_id"] for t in p["near_ties"]], [R5.QIDS[18]])
        self.assertEqual(p["equal"], C["n"])                    # the subnet's rows: all equal
        self.assertIn("1 near-tie(s) tolerated", out)

    def test_a_flip_wider_than_a_near_tie_refuses(self):
        row, steps = flipped_row(55)
        self.assertGreater(steps, subnet.NEAR_TIE_UNITS)
        self.publish()
        code, out = self.land(host_embed({55: row}))
        self.assertEqual(code, 2, out)
        self.assertIn("parity FAILED", out)
        self.assertIn("this host's", out)

    def test_too_many_near_ties_refuse(self):
        row, _ = flipped_row(18)
        self.publish()
        code, out = self.land(host_embed({18: row}), "--near-tie-share", "0")
        self.assertEqual(code, 2, out)
        self.assertIn("near-tie", out)

    def test_too_few_questions_wait(self):
        self.publish()
        code, out = self.land(host_embed(), "--min-parity-questions", str(C["n"] + 1))
        self.assertEqual(code, 2, out)
        self.assertIn(f"WAITING: only {C['n']} picks checked; parity needs at least {C['n'] + 1}", out)
        code, out = self.land(host_embed(), "--min-own-questions", str(C["n"]))
        self.assertEqual(code, 2, out)
        self.assertIn("WAITING", out)
        self.assertIn("embed itself", out)

    def test_the_next_menu_bytes_not_in_the_store_wait(self):
        self.publish(reprice=True, store_next_menu=False)
        code, out = self.land(host_embed())
        self.assertEqual(code, 2, out)
        self.assertIn("WAITING: the menu", out)
        self.assertIn("not in the store yet", out)

    def test_missing_exam_embeddings_name_the_object(self):
        self.publish(store_emb=False)
        with self.assertRaises(Exception) as cm:
            self.land(host_embed())
        self.assertIn(f"70/emb/e{SPEC_EPOCH:08d}.bin", str(cm.exception))
        self.assertIn("are not in the store", str(cm.exception))

    def test_an_unreadable_pool_is_a_local_error(self):
        self.publish()
        Path(self.pool).write_text("{}")
        code, out = self.land(host_embed())
        self.assertEqual(code, 2, out)
        self.assertIn("LOCAL ERROR: the v5 pool file", out)

    def test_rows_that_are_not_the_subnets_are_a_local_error(self):
        self.publish()
        off = R5.H[3].astype(np.float64).copy()
        off[0] += 3e-4                                           # beyond the subnet's 1e-4
        code, out = self.land(host_embed({3: off}))
        self.assertEqual(code, 2, out)
        self.assertIn("LOCAL ERROR: this host's embeddings are not the subnet's", out)
        self.assertNotIn("REFUSED", out)

    def test_embeddings_that_are_not_the_specs_refuse(self):
        self.publish()
        other = emb_bytes(R5.H * 0.5)
        self.store.put(reveal_v5.emb_key(70, SPEC_EPOCH), other)  # the store serves other bytes
        code, out = self.land(host_embed())
        self.assertEqual(code, 2, out)
        self.assertIn("not the spec's", out)

    def test_the_exam_embeddings_are_cached_by_hash(self):
        self.publish()
        cache = str(self.d / "cache")
        self.assertEqual(self.land(host_embed(), cache=cache)[0], 0)
        key = reveal_v5.emb_key(70, SPEC_EPOCH)
        asked = sum(u.endswith(key) for u in self.store.requests)
        self.assertEqual(asked, 1)
        self.assertTrue(Path(cache, "exam-emb", hashlib.sha256(emb_bytes()).hexdigest() + ".bin").exists())
        self.store.objects.pop(key)
        self.assertEqual(self.land(host_embed(), cache=cache)[0], 0)  # from the cache

    def test_the_next_menu_not_published_waits(self):
        self.publish(publish_next=False)
        code, out = self.land(host_embed())
        self.assertEqual(code, 2, out)
        self.assertIn("WAITING", out)

    def test_decoding_is_strict(self):
        data = emb_bytes()
        sha = hashlib.sha256(data).hexdigest()
        qids, rows = reveal_v5.decode_exam_embeddings(data, sha)
        self.assertEqual((qids, rows.shape), (list(R5.QIDS), (C["n"], 1024)))
        for bad in (data[:-4], b"{}\n" + data.split(b"\n", 1)[1], data + b"\0" * 4):
            with self.subTest(len(bad)), self.assertRaises(subnet.ParityError):
                reveal_v5.decode_exam_embeddings(bad, hashlib.sha256(bad).hexdigest())


class OldInputsFail(LandBase):
    """Cases the code before this change gets wrong (it read the reveal's own menu and
    embedded the pool's texts), shown by running that path (run_parity_v5 without the exam's
    menu and rows), and that the new path lands."""

    def old_path(self):
        menus = menu_v4.MenuStore(str(self.d / "oldmenus"), bucket="fugal-reveals",
                                  opener=self.store.opener)
        return subnet.run_parity_v5(str(self.d / "head.npz"), [("r", self.reveal)], R5.embed,
                                    menus.for_reveal, R5.TEXTS)[:2]

    def test_a_next_menu_priced_otherwise(self):
        menu = repriced_next_menu()
        self.assertNotEqual(reveal_v5.menu_costs_nd(menu), reveal_v5.menu_costs_nd(R5.MENU))
        rows, W, b, _ = R5.HEADS["holder"]
        lam = Fraction(C["heads"]["holder"]["lam"])
        on_next = menu_v4.picks_and_odds(W, b, rows, menu, R5.H, lam=lam)[1]
        self.assertNotEqual(list(on_next), [p or None for p in C["picks"][HOLDER]])  # picks move
        self.publish(reprice=True)
        results, problems = self.old_path()
        self.assertEqual(results, [])
        self.assertIn("does not price the entries", problems[0])        # the finney refusal
        code, out = self.land(host_embed())
        self.assertEqual(code, 0, out)
        self.assertEqual(self.record()["parity"][0]["equal"], C["n"])

    def test_remixed_rows_that_are_not_the_pool_texts(self):
        self.publish(remix_rows=True)
        results, problems = self.old_path()
        self.assertEqual(problems, [])
        self.assertTrue(results[0].mismatches)                         # the finney "parity FAILED"
        self.assertTrue({m["question_id"] for m in results[0].mismatches} <= set(REMIXED))
        code, out = self.land(host_embed())
        self.assertEqual(code, 0, out)
        p = self.record()["parity"][0]
        self.assertEqual((p["equal"], p["own_questions"]), (C["n"], C["n"] - len(REMIXED)))

    def test_both_at_once(self):
        self.publish(reprice=True, remix_rows=True)
        self.assertTrue(self.old_path()[1])
        self.assertEqual(self.land(host_embed())[0], 0)


class Switch511(unittest.TestCase):
    def test_per_network(self):
        self.assertEqual(reveal_v5.v5_1_1_first_epoch(70, env={}), 26784)
        self.assertIsNone(reveal_v5.v5_1_1_first_epoch(552, env={}))       # off without the variable
        self.assertEqual(reveal_v5.v5_1_1_first_epoch(552, env={"FUGAL_V5_1_1_BLOCK": "3600"}), 10)
        self.assertEqual(reveal_v5.v5_1_1_first_epoch(70, env={"FUGAL_V5_1_1_BLOCK": "7200"}), 20)
        for bad in ("3601", "x", "-360"):
            with self.subTest(bad), self.assertRaises(subnet.LocalInputError):
                reveal_v5.v5_1_1_first_epoch(70, env={"FUGAL_V5_1_1_BLOCK": bad})

    def test_the_menu_epoch(self):
        self.assertEqual(reveal_v5.spec_menu_epoch(26813), 26812)          # finney, on
        self.assertEqual(reveal_v5.spec_menu_epoch(26783), 26781)          # before the switch
        self.assertEqual(reveal_v5.spec_menu_epoch(26813, None), 26811)    # off on that chain


class FollowerOperability(TF.Base):
    """A parity refusal is an expected state (exit 4, the unit lists it in
    SuccessExitStatus); a served head that lags a published seat holder past
    --lag-alert-hours prints one LAGGING line and exits 5; a real error still fails."""

    def setUp(self):
        super().setUp()
        self.embed = R5.embed
        self.pool = R5.pool_file(self.d / "pool.json")

    def publish(self, eid, mutate=None, exam=False, scenario="hold"):
        r, src = R5.build(scenario)
        if exam:                                   # a v5.1 spec: the root's exam rows
            v51(r)
            self.store.put(reveal_v5.emb_key(70, SPEC_EPOCH), emb_bytes())
        r["epoch_id"] = eid
        menu = menu_v4.parse(menu_v4.carried(R5.MENU.raw, menu_v4.epoch_index(eid)))
        r["menu"]["epoch"], r["menu"]["hash"] = eid, menu.hash
        if mutate:
            mutate(r)
        self.put_reveal(r)
        for name in ("holder", "challenger"):
            self.put_head(R5.HEADS[name][3])
        self.store.put(menu_v4.menu_key(70, hashlib.sha256(src).hexdigest()), src)

    def flip(self, r):
        doc = json.loads(r["exam_spec_v5"]["spec"])
        p = doc["picks"][HOLDER]
        p[0] = next(e for e in R5.MENU.full_ids() if e != p[0])
        text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
        r["exam_spec_v5"].update(spec=text, spec_hash=hashlib.sha256(text.encode()).hexdigest())

    def state(self):
        return json.loads((self.heads / "follow-state.json").read_text())

    def test_a_refusal_is_not_a_failure_until_it_lags_too_long(self):
        self.publish(TF.epoch(30000), mutate=self.flip)
        self.publish(TF.epoch(30001), mutate=self.flip)
        code, out = self.run_main("--pool", self.pool)
        self.assertEqual(code, 4, out)
        self.assertIn("parity FAILED", out)
        self.assertNotIn("LAGGING", out)
        lag = self.state()["lag"]
        self.assertEqual((lag["holder"], lag["served"]), (HOLDER, None))
        # Remembered: the next run says so, still exit 4, the clock keeps running.
        code, out = self.run_main("--pool", self.pool)
        self.assertEqual(code, 4, out)
        self.assertIn("REFUSED (already", out)
        self.assertEqual(self.state()["lag"]["since"], lag["since"])
        # Past the alert threshold: one LAGGING line, exit 5.
        st = self.state()
        st["lag"]["since"] = "2026-12-04T00:00:00+00:00"
        (self.heads / "follow-state.json").write_text(json.dumps(st))
        code, out = self.run_main("--pool", self.pool, "--lag-alert-hours", "3")
        self.assertEqual(code, 5, out)
        lines = [ln for ln in out.splitlines() if "LAGGING:" in ln]
        self.assertEqual(len(lines), 1, out)
        self.assertIn(f"seat holder is {HOLDER[:16]}", lines[0])
        self.assertIn("alert at 3 h", lines[0])
        # 0 never alerts.
        self.assertEqual(self.run_main("--pool", self.pool, "--lag-alert-hours", "0")[0], 4)

    def test_serving_the_holder_clears_the_lag(self):
        self.publish(TF.epoch(30000))
        self.publish(TF.epoch(30001))
        st = {"lag": {"since": "2026-12-04T00:00:00+00:00", "served": None, "holder": HOLDER}}
        self.heads.mkdir(parents=True, exist_ok=True)
        (self.heads / "follow-state.json").write_text(json.dumps(st))
        code, out = self.run_main("--pool", self.pool)
        self.assertEqual(code, 0, out)                 # switched: no LAGGING even though it was
        self.assertIn("SWITCHED", out)
        self.assertNotIn("lag", self.state())
        code, out = self.run_main("--pool", self.pool)
        self.assertEqual(code, 0, out)
        self.assertIn("UNCHANGED", out)

    def test_waiting_for_the_next_menu_is_not_a_refusal(self):
        self.publish(TF.epoch(30000))
        code, out = self.run_main("--pool", self.pool)
        self.assertEqual(code, 0, out)
        self.assertIn("WAITING", out)
        self.assertNotIn("refused", self.state())
        self.assertIn("lag", self.state())             # the holder's head is published

    def test_broken_local_embeddings_fail_loudly_and_are_not_a_refusal(self):
        self.publish(TF.epoch(30000), exam=True)
        self.publish(TF.epoch(30001), exam=True)
        off = R5.H[3].astype(np.float64).copy()
        off[0] += 3e-4
        code, out = self.run_main("--pool", self.pool, embed=host_embed({3: off}))
        self.assertEqual(code, 2, out)
        self.assertIn("LOCAL ERROR: this host's embeddings are not the subnet's", out)
        st = self.state()
        self.assertNotIn("refused", st)                # not remembered: the next run checks again
        self.assertNotIn("lag", st)                    # and not the seat's lag
        self.assertIsNone(self.pointer())
        code, out = self.run_main("--pool", self.pool, embed=host_embed())
        self.assertEqual(code, 0, out)
        self.assertIn("SWITCHED", out)

    def test_an_unreadable_pool_fails_loudly(self):
        self.publish(TF.epoch(30000), exam=True)
        self.publish(TF.epoch(30001), exam=True)
        Path(self.pool).write_text("[]")
        code, out = self.run_main("--pool", self.pool, embed=host_embed())
        self.assertEqual(code, 2, out)
        self.assertIn("LOCAL ERROR: the v5 pool file", out)
        self.assertNotIn("refused", self.state())

    def test_missing_exam_embeddings_are_unreachable_and_say_what(self):
        self.publish(TF.epoch(30000), exam=True)
        self.publish(TF.epoch(30001), exam=True)
        self.store.objects.pop(reveal_v5.emb_key(70, SPEC_EPOCH))
        code, out = self.run_main("--pool", self.pool, embed=host_embed())
        self.assertEqual(code, 3, out)
        self.assertIn(f"gs://fugal-reveals/70/emb/e{SPEC_EPOCH:08d}.bin", out)
        self.assertIn("are not in the store", out)

    def test_a_deliberate_hold_does_not_feed_the_lag_clock(self):
        self.publish(TF.epoch(30000))
        self.publish(TF.epoch(30001))
        self.assertEqual(self.run_main("--pool", self.pool)[0], 0)       # serving the holder

        def worse(r):
            ev = r["seat_v5"]["evidence"]
            d = ev["heads"][R5.HASH["challenger"]]
            d.pop("vs_holder", None)
            d["holder_over_upgrade"] = {"n": 2000, "lower": 500000, "passes": True}
            ev["holder_before"] = HOLDER
        self.publish(TF.epoch(30002), mutate=worse, scenario="take")
        self.publish(TF.epoch(30003), mutate=worse, scenario="take")
        st = self.state()
        st["lag"] = {"since": "2026-12-04T00:00:00+00:00", "served": HOLDER, "holder": "x" * 64}
        (self.heads / "follow-state.json").write_text(json.dumps(st))
        code, out = self.run_main("--pool", self.pool, "--lag-alert-hours", "1")
        self.assertEqual(code, 0, out)
        self.assertIn("HELD", out)
        self.assertNotIn("LAGGING", out)
        self.assertNotIn("lag", self.state())

    def test_an_unknown_protocol_still_fails(self):
        self.publish(TF.epoch(30000), mutate=lambda r: r.update(protocol_version=9,
                                                                 champion={"champion": HOLDER}))
        code, out = self.run_main("--pool", self.pool)
        self.assertEqual(code, 1, out)
        self.assertIn("does not serve", out)


if __name__ == "__main__":
    unittest.main()
