"""Claims about tables, with made-up genes and cell types. The definitions are compared with numpy and scipy."""

import numpy as np
import pytest
from scipy import stats

from tracecheck import Loader, check, test_loader
from tracecheck.core import Axis, Data
from tracecheck.library import Library
from tracecheck.meanings import Missing

LIBRARY = Library()
RANDOM = np.random.default_rng(0)
GENES = [f"gene{i}" for i in range(600)]
TYPES = ["red", "green", "blue", "gray"]


def table(values, axes=("gene",), labels=None):
    values = np.asarray(values, float)
    labels = labels or {}
    return Data(values, list(axes), {a: Axis(n, labels.get(a, [f"{a}{i}" for i in range(n)])) for a, n in zip(axes, values.shape)})


def apply(name, **given):
    return LIBRARY.apply(name, None, **given)


def test_the_genes_of_two_tables_are_matched_by_name():
    x = table([1, 2, 3], labels={"gene": ["a", "b", "c"]})
    y = table([30, 10, 40], labels={"gene": ["c", "a", "d"]})
    both = apply("in_common", x=x, over="gene", others=[y])
    assert both.about["gene"].labels == ["a", "c"] and both.values.tolist() == [1, 3]
    assert apply("in_order_of", x=y, over="gene", other=both).values.tolist() == [10, 30]
    with pytest.raises(Missing, match="gene b"):
        apply("in_order_of", x=y, over="gene", other=x)
    found = apply("in_order_of", x=y, over="gene", other=x, absent_is_missing=True)
    assert found.values == pytest.approx([10, np.nan, 30], nan_ok=True)


def test_missing_values_can_count_as_a_stated_value():
    assert apply("missing_as", x=table([1, np.nan, 3]), value=0).values.tolist() == [1, 0, 3]


def test_bins_agree_with_numpy():
    x = RANDOM.integers(0, 50, 500).astype(float)  # many equal values
    edges = np.quantile(x, np.arange(1, 10) / 10)
    found = apply("quantile_bin", x=table(x), over="gene", bins=10)
    assert np.array_equal(found.values, np.searchsorted(edges, x, side="left"))
    other = table(RANDOM.integers(0, 3, 500))
    crossed = apply("crossed_bins", sorts=[found, other], over="gene").values
    assert np.array_equal(crossed, found.values * 3 + other.values)


def test_missing_values_can_have_a_bin_of_their_own():
    x = np.r_[RANDOM.random(90), np.full(10, np.nan)]
    found = apply("quantile_bin", x=table(x), over="gene", bins=3, missing_apart=True).values
    assert np.bincount(found.astype(int)).tolist() == [30, 30, 30, 10] and (found[90:] == 3).all()


def test_the_value_of_the_smaller_one():
    first, second = table([0.1, 0.5, np.nan, 0.2]), table([0.3, 0.2, 0.9, 0.2])
    found = apply("of_smaller", values=[table([1, 2, 3, 4]), table([5, 6, 7, 8])], by=[first, second])
    assert found.values.tolist() == [1, 6, 7, 4]


def test_corrections_for_many_tests_agree_with_scipy():
    p = np.r_[RANDOM.random(300), RANDOM.random(40) / 1000, 0.5, 0.5, 1]
    q = stats.false_discovery_control(p)
    assert apply("benjamini_hochberg", p=table(p), over="gene").values == pytest.approx(q)
    assert np.array_equal(apply("passes_fdr", p=table(p), over="gene", rate=0.05).values, q <= 0.05)
    assert not apply("passes_fdr", p=table([0.5, 0.9]), over="gene", rate=0.05).values.any()


def test_matched_sets_agree_with_an_independent_simulation():
    n, bins = 400, RANDOM.integers(0, 4, 400)
    x = RANDOM.normal(1, 1, (n, 2)) + bins[:, None]  # the bins differ, so unmatched sets would be wrong
    chosen = np.r_[np.flatnonzero(bins == 3)[:12], np.flatnonzero(bins == 1)[:5]]
    member = np.isin(np.arange(n), chosen)
    found, expected, fold, p = apply("matched_sets", x=table(x, ("gene", "type")), in_set=table(member), bins=table(bins),
                                     over="gene", repetitions=5000, seed=1)
    draws = np.array([np.concatenate([RANDOM.choice(np.flatnonzero(bins == b), k, replace=False) for b, k in ((3, 12), (1, 5))])
                      for _ in range(5000)])
    means = x[draws].mean(axis=1)
    assert found.values == pytest.approx(x[chosen].mean(axis=0))
    assert expected.values == pytest.approx((12 * x[bins == 3].mean(axis=0) + 5 * x[bins == 1].mean(axis=0)) / 17, abs=0.02)
    assert fold.values == pytest.approx(found.values / expected.values)
    assert p.values == pytest.approx((means >= found.values).mean(axis=0), abs=0.03)


def test_shuffled_slopes_agree_with_an_independent_simulation():
    n, bins = 300, RANDOM.integers(0, 5, 300)
    x, other = RANDOM.random((n, 2)) + bins[:, None] / 5, RANDOM.random(n)
    y = bins + 0.5 * x[:, 0] + other + RANDOM.normal(0, 1, n)  # x and y share the bins, so the expected slope is not 0
    found, expected, corrected, z, p = apply("shuffled_slope", y=table(y), x=table(x, ("gene", "type")), over="gene",
                                             bins=table(bins), repetitions=3000, seed=2, others=[table(other)])

    def slopes(values):
        return [np.linalg.lstsq(np.c_[x[:, k], np.ones(n), other], values, rcond=None)[0][0] for k in (0, 1)]
    shuffled = []
    for _ in range(3000):
        order = np.arange(n)
        for b in range(5):
            order[bins == b] = RANDOM.permutation(order[bins == b])
        shuffled.append(slopes(y[order]))
    mean, spread = np.mean(shuffled, axis=0), np.std(shuffled, axis=0, ddof=1)
    assert found.values == pytest.approx(slopes(y))
    assert expected.values == pytest.approx(mean, abs=5 * spread.max() / np.sqrt(3000))
    assert z.values == pytest.approx((found.values - mean) / spread, abs=0.25)
    assert corrected.values == pytest.approx(found.values - expected.values)
    assert p.values == pytest.approx((np.array(shuffled) >= found.values).mean(axis=0), abs=0.04)


# ---- a whole claim ------------------------------------------------------------------------

def meaning(value):
    return {"value": value, "source": "made up", "confirmed_by": None}


class Table(Loader):
    name, version = "made-up table", "1"

    def __init__(self, name, variables, axes, members=None):
        self.about, self.variables, self.axes, self.members = name, variables, axes, members or {}

    def identify(self):
        return {"id": self.about, "version": 1, "fingerprint": None}

    def describe(self):
        return {"variables": {v: {"axes": self.axes, "measures": meaning(v), "unit": meaning("1"), "history": meaning([]),
                                  "names": [v], **more} for v, (_, _, more) in self.variables.items()},
                "axes": {"gene": {"independent": meaning("neighboring genes are not")}, "type": {
                    "members_meaning": meaning("class of a cell type"), "members": self.members,
                    "selections": {"class=color": {"names": ["colored types"]}}}}}

    def read(self, variable, observation):
        values, labels, _ = self.variables[variable]
        return values, labels


def loaders(missing=False):
    """Risk genes are more specific to red cells. The two tables list different genes in different orders."""
    random = np.random.default_rng(3)
    p, expression = random.uniform(0.2, 1, 600), random.gamma(2, 1, (600, 4))
    p[:30] = 1e-6
    expression[:30, 0] *= 3
    if missing:
        p[599] = np.nan
    order = random.permutation(600)[:590]
    while not np.isin(np.arange(30), order).all():
        order = random.permutation(600)[:590]
    more = {"missing": meaning(True)} if missing else {}
    return [Table("risk-1", {"risk": (p, {"gene": GENES}, more)}, ["gene"]),
            Table("atlas-1", {"expression": (expression[order], {"gene": [GENES[i] for i in order], "type": TYPES}, {})},
                  ["gene", "type"], {t: {"class": "none" if t == "gray" else "color"} for t in TYPES})]


def claim(**changes):
    return {"trace": 0.3, "panel": "made up",
            "datasets": {"genes": {"id": "risk-1", "version": 1}, "atlas": {"id": "atlas-1", "version": 1}},
            "use": {"p": {"dataset": "genes", "variable": "risk"},
                    "e": {"dataset": "atlas", "variable": "expression", "axes": {"type": {"class": "color"}}}},
            "steps": [{"both": {"in_common": {"x": "$p", "over": "gene", "others": ["$e"]}}},
                      {"specific": {"share": {"x": "$e", "over": "type"}}},
                      {"matched": {"in_order_of": {"x": "$specific", "over": "gene", "other": "$both"}}},
                      {"hit": {"passes_fdr": {"p": "$both", "over": "gene", "rate": 0.05}}},
                      {"hits": {"total_number": {"x": "$hit", "over": "gene"}}},
                      {"bins": {"quantile_bin": {"x": "$both", "over": "gene", "bins": 1}}},
                      {"set": {"matched_sets": {"x": "$matched", "in_set": "$hit", "bins": "$bins", "over": "gene",
                                                "repetitions": 1000, "seed": 0}}},
                      {"q": {"benjamini_hochberg": {"p": "$set.p", "over": "type"}}}],
            "text": "Genes with risk have a higher share of their expression in red than in other colored types.",
            "labels": {"risk": "genes.variables.risk", "expression": "atlas.variables.expression",
                       "colored types": "atlas.axes.type.selections.class=color"},
            "states": [{"larger": "set.fold.red", "than": 1}, {"larger": "set.fold.red", "than": "set.fold.blue"}],
            "result": {"hits": 30, "set.fold.red": 1.5, "q.red": 0.003},
            "tolerance": {"absolute": 0, "set.fold.*": {"absolute": 0.2}, "q.*": {"absolute": 0.001}},
            "written_by": {"name": "test", "saw_code": False}, **changes}


@pytest.fixture(autouse=True)
def more_definitions(tmp_path):
    (tmp_path / "more.yaml").write_text("total_number:\n  version: 1\n  says: a sum\n  tested_in: here\n"
                                        "  formula: |\n    def total_number(x, over):\n        return sum(x, over)\n")
    return Library(tmp_path)


def test_a_claim_about_two_tables(more_definitions):
    report = check(claim(), loaders(), more_definitions)
    assert report["answer"] == "consistent", report["reasons"]
    assert set(report["recordings"]) == {"genes", "atlas"} and "genes.variables.risk.unit" in report["meanings"]
    assert "matched_sets" in report["definitions"] and "quantile" in report["definitions"]
    assert any(r.startswith("set treats every gene as independent. Stated about this: genes: neighboring genes are not")
               for r in report["remarks"])
    assert all(test_loader(loader) == [] for loader in loaders())


@pytest.mark.parametrize("changes, answer, reason", [
    ({"result": {"hits": 31}}, "inconsistent", "hits is 31 in the figure, but 30"),
    ({"result": {"set.fold.gray": 1}}, "cannot tell", "set.fold.gray, which the claim does not compute"),
    ({"states": [{"larger": "set.fold.blue", "than": "set.fold.red"}]}, "inconsistent", "is larger than set.fold.red"),
    ({"labels": {"risk": "genes.variables.risk", "expression": "atlas.variables.expression"}}, "cannot tell",
     "no word of the text is traced to atlas.axes.type.selections.class=color"),
    ({"datasets": {"genes": {"id": "risk-1", "version": 2}, "atlas": {"id": "atlas-1", "version": 1}}}, "inconsistent",
     "version 2"),
    ({"datasets": {"genes": {"id": "risk-2", "version": 1}, "atlas": {"id": "atlas-1", "version": 1}}}, "cannot tell",
     "no loader gives the dataset risk-2"),
    ({"steps": [{"q": {"bonferroni": {"p": "$nothing", "over": "gene"}}}]}, "cannot tell", "q uses nothing"),
    ({"steps": [{"q": {"bonferroni": {"x": "$p", "over": "gene"}}}]}, "cannot tell", "unknown: x. Not stated: p"),
    ({"steps": [{"q": {"cluster": {"x": "$p"}}}]}, "cannot tell", "unknown definition: cluster"),
    ({"steps": [{"q": {"average_of": {"tables": ["$p", "$e"]}}}]}, "inconsistent", "do not belong together"),
])
def test_what_a_claim_about_tables_cannot_say(more_definitions, changes, answer, reason):
    report = check(claim(**changes), loaders(), more_definitions)
    assert report["answer"] == answer and any(reason in r for r in report["reasons"]), report["reasons"]


def test_missing_values_of_a_table(more_definitions):
    report = check(claim(), loaders(missing=True), more_definitions)
    assert report["answer"] == "cannot tell" and "does not state how they are treated" in report["reasons"][0]


def test_an_open_meaning_of_a_table_is_computed_both_ways(more_definitions):
    both = loaders()
    both[0].variables["risk"][2]["unit"] = {"any_of": ["1", "cm"], "source": "test"}
    report = check(claim(), both, more_definitions)
    assert report["answer"] == "cannot tell" and "genes.variables.risk.unit" in report["reasons"][0]
