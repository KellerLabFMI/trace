import copy

import numpy as np
import pytest

from tests.known_errors import CLAIM, Changed
from tracecheck import check
from tracecheck.library import Library
from tracecheck.statistics import nested

LIBRARY = Library()


def groups(random, shift, animals=8, cells=30, between=1.0):
    return {g: {f"{g}{a}": dict(enumerate(random.normal(random.normal(0, between) + s, 1, cells)))
                for a in range(animals)} for g, s in (("a", 0), ("b", shift))}


def test_bootstrap_agrees_with_the_known_error_of_the_mean():
    """With equal clusters, the variance is that of the cluster means plus that of the cells within."""
    data = groups(np.random.default_rng(3), 0.5)
    out = nested(LIBRARY, data, "hierarchical bootstrap", repetitions=4000)
    values = np.array([list(c.values()) for c in data["a"].values()])
    expected = np.sqrt(values.mean(axis=1).var() / 8 + values.var(axis=1).mean() / (8 * 30))
    assert out["bootstrap_sd.a"] == pytest.approx(expected, rel=0.05)
    assert out["mean.a"] == pytest.approx(values.mean()) and out["n.a"] == 240 and out["clusters.a"] == 8


def test_bootstrap_does_not_take_cells_for_animals():
    """Without an effect, 5% of all tests should be significant. With few animals it is somewhat more."""
    random, found = np.random.default_rng(1), 0
    for _ in range(100):
        found += nested(LIBRARY, groups(random, 0, cells=20), "hierarchical bootstrap", repetitions=300)["p"] < 0.05
    assert found <= 18  # a t-test over cells finds most of them


def test_p_is_never_zero():
    assert nested(LIBRARY, groups(np.random.default_rng(0), 50), "hierarchical bootstrap", repetitions=200)["p"] == 1 / 200


def cells(claim, **compare):
    claim = copy.deepcopy(claim)
    claim["steps"][-1] = {"mean": {"over": "trial"}}
    claim["compare"] = {"unit": "cell", "within": "animal", "test": "paired hierarchical bootstrap",
                        "repetitions": 500, **compare}
    claim["states"]["p_below"] = 0.01  # 500 repetitions cannot show less than 1 / 500
    claim["result"] = {"change": 0.2405, "n.control": 72}
    return claim


def test_nested_claim():
    report = check(cells(CLAIM), Changed(lambda d: None))
    assert report["answer"] == "consistent", report["reasons"]
    assert report["computed"]["clusters.control"] == 6


def test_unpaired_bootstrap_on_the_same_animals_is_found():
    report = check(cells(CLAIM, test="hierarchical bootstrap"), Changed(lambda d: None))
    assert report["answer"] == "inconsistent" and "different animals" in report["reasons"][0]


def test_sites_of_the_same_animal_are_not_independent():
    def sites(description):
        description["properties"]["site"] = {"source": "test"}
        for about in description["observations"].values():
            number = int(about["animal"][-1])
            about["site"], about["animal"] = f"site-{number}", f"animal-{(number + 1) // 2}"
    report = check(cells(CLAIM, within="site"), Changed(sites))
    assert report["answer"] == "inconsistent" and "every site as independent" in report["reasons"][0]


def with_gap(whole_cell=False):
    def change(description):
        description["variables"]["activity"]["missing"]["value"] = True
        del description["variables"]["activity"]["expect"]  # the gap shifts the median a little
    loader = Changed(change)
    loader.data["rec-1-drug"]["activity"][3, slice(None) if whole_cell else slice(100, 110)] = np.nan
    return loader


def test_missing_values():
    assert "how they are treated" in check(CLAIM, with_gap())["reasons"][0]
    claim = {**CLAIM, "missing": "skip"}
    assert check(claim, with_gap())["answer"] == "consistent"
    report = check(claim, with_gap(whole_cell=True))
    assert report["answer"] == "inconsistent"


def test_wrong_number_of_cells_is_found():
    def size(description):
        description["axes"]["cell"]["size"] = {"value": 14, "source": "test"}
    report = check(CLAIM, Changed(size))
    assert report["answer"] == "inconsistent" and "should have 14 values along cell, but has 12" in report["reasons"][0]
