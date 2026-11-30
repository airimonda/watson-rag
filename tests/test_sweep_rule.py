"""The retrieval sweep's selection rule (pure function), no models, no data.
Run: python tests/test_sweep_rule.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
from sweep_retrieval import accept_candidate  # noqa: E402

PACKS = ["a", "b", "c", "d"]


def mk(gold, ndcg=50.0):
    """gold: 4 gold_in_context values (0-1); ndcg: one value or 4 values (0-100)."""
    nd = ndcg if isinstance(ndcg, (list, tuple)) else [ndcg] * 4
    return {p: {"gold_in_context": g, "ndcg10": n} for p, g, n in zip(PACKS, gold, nd)}


CUR = mk([0.70, 0.70, 0.70, 0.70])


def test_accept_one_point_with_three_of_four():
    # mean +0.0125, one pack lower (3 of 4 >= current)
    assert accept_candidate(CUR, mk([0.75, 0.74, 0.70, 0.69])) is True
    # exactly +1.0 point on the mean, all packs equal or better
    assert accept_candidate(CUR, mk([0.71, 0.71, 0.71, 0.71])) is True


def test_reject_one_point_with_two_of_four():
    # mean +0.02 but only 2 of 4 packs are at least as good
    assert accept_candidate(CUR, mk([0.80, 0.80, 0.69, 0.69])) is False


def test_reject_gain_below_one_point():
    assert accept_candidate(CUR, mk([0.71, 0.71, 0.71, 0.70])) is False   # +0.75 pt
    assert accept_candidate(CUR, mk([0.70, 0.70, 0.70, 0.70])) is False   # tie keeps current


def test_reject_ndcg_drop_over_half_point():
    assert accept_candidate(CUR, mk([0.75] * 4, ndcg=49.4)) is False      # -0.6
    assert accept_candidate(CUR, mk([0.75] * 4, ndcg=49.5)) is True       # -0.5 exactly is allowed
    assert accept_candidate(CUR, mk([0.75] * 4, ndcg=[49.0, 52.0, 50.0, 50.0])) is True   # mean is what counts


def test_ties_keep_current():
    assert accept_candidate(CUR, dict(CUR)) is False
    better_ndcg_only = mk([0.70] * 4, ndcg=60.0)
    assert accept_candidate(CUR, better_ndcg_only) is False               # ndcg alone never wins


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print("%d tests passed" % n)
