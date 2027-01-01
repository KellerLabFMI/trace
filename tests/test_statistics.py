"""The definitions of tests and distributions are compared with scipy."""

import numpy as np
import pytest
from scipy import special, stats

from tracecheck.core import Data
from tracecheck.library import Library
from tracecheck.meanings import Contradiction
from tracecheck.statistics import summarize

LIBRARY = Library()


def number(name, *given, **more):
    found = LIBRARY.apply(name, None, *(Data(np.asarray(float(g))) for g in given), **more)
    return float(found.values)


def found(a, b, test, **options):
    groups = {g: {f"{i}" if "paired t" == test or test == "signed rank" else f"{g}{i}": v for i, v in enumerate(x)}
              for g, x in (("a", a), ("b", b))}
    out = summarize(LIBRARY, groups, test, **options)
    return out["statistic"], out["p"]


@pytest.mark.parametrize("x", [0.01, 0.5, 3, 47.5, 9000])
def test_log_gamma(x):
    assert number("log_gamma", x) == pytest.approx(special.gammaln(x), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("degrees", [1, 2.7, 11, 200, 17000])
@pytest.mark.parametrize("t", [0, 0.3, -1.5, 4, 25])
def test_t_distribution(t, degrees):
    assert number("t_beyond", t, degrees) == pytest.approx(2 * stats.t.sf(abs(t), degrees), rel=1e-9)


@pytest.mark.parametrize("z", [0, 0.1, -1.96, 2.999, 3.001, 8, 30])
def test_normal_distribution(z):
    assert number("normal_beyond", z) == pytest.approx(2 * stats.norm.sf(abs(z)), rel=1e-11)


@pytest.mark.parametrize("p", [1, 0.999, 0.4, 0.0027, 1e-9, 1e-200])
def test_signed_z_is_the_z_of_the_one_sided_p(p):
    above, below = (number("signed_z", p, ratio) for ratio in (1.3, 0.7))
    assert above == pytest.approx(stats.norm.isf(p / 2), rel=1e-9, abs=1e-9)
    assert below == pytest.approx(stats.norm.isf(1 - p / 2) if p > 1e-9 else -above, rel=1e-9, abs=1e-9)


def test_signed_z_needs_both_values():
    assert np.isnan(number("signed_z", np.nan, 2)) and np.isnan(number("signed_z", 0.1, np.nan))
    assert number("signed_z", 0.05, np.inf) == pytest.approx(1.959964, rel=1e-6)


@pytest.mark.parametrize("n, m", [(3, 5), (12, 9), (70, 80)])
def test_t_tests(n, m):
    random = np.random.default_rng(n)
    a, b = random.normal(size=n), random.normal(0.5, 2, m)
    assert found(a, b, "unpaired t") == pytest.approx(stats.ttest_ind(b, a), rel=1e-9)
    assert found(a, b, "welch t") == pytest.approx(stats.ttest_ind(b, a, equal_var=False), rel=1e-9)
    assert found(a, a[::-1] * 2 + 1, "paired t") == pytest.approx(stats.ttest_rel(a[::-1] * 2 + 1, a), rel=1e-9)
    with pytest.raises(Contradiction):
        found(a, a, "paired t")


@pytest.mark.parametrize("n, m", [(4, 6), (11, 8), (40, 50)])
def test_rank_tests(n, m):
    random = np.random.default_rng(n)
    a, b, c = random.normal(size=n), random.normal(0.5, 2, m), random.normal(0.3, 1, n)
    for exact, method in ((True, "exact"), (False, "asymptotic")):
        assert found(a, b, "rank sum", exact=exact) == pytest.approx(stats.mannwhitneyu(b, a, method=method), rel=1e-9)
    for exact, method in ((True, "exact"), (False, "approx")):
        assert found(a, c, "signed rank", exact=exact) == pytest.approx(stats.wilcoxon(c, a, method=method), rel=1e-9)


def test_rank_tests_with_equal_values():
    """scipy uses a normal distribution here. The exact answer is compared with a count of all possibilities."""
    a, b = [1, 2, 2, 5], [2, 3, 5, 5, 7]
    assert found(a, b, "rank sum", exact=False) == pytest.approx(stats.mannwhitneyu(b, a, method="asymptotic"))
    every = stats.permutation_test((b, a), lambda x, y: stats.rankdata(np.r_[x, y])[:len(x)].sum(), n_resamples=np.inf)
    assert found(a, b, "rank sum")[1] == pytest.approx(every.pvalue)
    change = np.array([1, -1, 2, 2, 3, 0])
    ranks = stats.rankdata(abs(change[:-1]))
    sums = np.array([(ranks * [i >> k & 1 for k in range(5)]).sum() for i in range(32)])
    assert found(np.zeros(6), change, "signed rank") == pytest.approx((1.5, 2 * np.mean(sums <= 1.5)))


def test_summary():
    out = summarize(LIBRARY, {"a": {"x": 1.0, "y": 2.0, "z": 4.0}, "b": {"z": 6.0, "x": 2.5, "y": 2.2}}, "paired t")
    assert out["change.z"] == 2 and out["change"] == pytest.approx((1.5 + 0.2 + 2) / 3)
    assert out["p"] == pytest.approx(stats.ttest_rel([2.5, 2.2, 6], [1, 2, 4]).pvalue)
    assert out["sem.a"] == pytest.approx(stats.sem([1, 2, 4])) and out["median.a"] == 2
