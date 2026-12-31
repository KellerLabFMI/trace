"""Statistical tests of the core (SPEC K1). All are two-sided."""

import numpy as np
from scipy import stats

PAIRED = {
    "paired t": lambda a, b: stats.ttest_rel(b, a),
    "signed rank": lambda a, b: stats.wilcoxon(b, a),
}
UNPAIRED = {
    "unpaired t": lambda a, b: stats.ttest_ind(b, a),
    "welch t": lambda a, b: stats.ttest_ind(b, a, equal_var=False),
    "rank sum": lambda a, b: stats.mannwhitneyu(b, a, alternative="two-sided"),
}

NESTED = {"hierarchical bootstrap", "paired hierarchical bootstrap"}
TESTS = {*PAIRED, *UNPAIRED, *NESTED}
SEED = 0  # fixed, so that the same check always gives the same answer


def _resampled_means(clusters, picks, random):
    """Mean of all values after resampling clusters (rows of picks) and then the values within each."""
    means = np.empty(len(picks))
    for i, chosen in enumerate(picks):
        means[i] = np.concatenate([clusters[c][random.integers(0, len(clusters[c]), len(clusters[c]))]
                                   for c in chosen]).mean()
    return means


def nested(groups, test, repetitions):
    """Hierarchical bootstrap of the difference between two groups.

    groups: {name: {cluster: {unit: value}}}, e.g. cells in animals. In every repetition, clusters are
    drawn with replacement, then the units within each drawn cluster, and the mean of all drawn values is
    calculated. The two groups are drawn independently. In the paired test, both groups have the same
    clusters and units, and the change of every unit is resampled. With the differences d,
    p = 2 * min(share of d <= 0, share of d >= 0), but not less than 1 / repetitions.
    """
    random = np.random.default_rng(SEED)
    (first, a), (second, b) = groups.items()
    out = {}
    for name, clusters in groups.items():
        values = {c: np.array(list(units.values())) for c, units in clusters.items()}
        out[f"n.{name}"], out[f"clusters.{name}"] = sum(map(len, values.values())), len(values)
        out[f"mean.{name}"] = np.concatenate(list(values.values())).mean()
        out.update({f"value.{name}.{c}": v.mean() for c, v in values.items()})
    if test == "paired hierarchical bootstrap":
        change = [np.array([b[c][unit] - a[c][unit] for unit in a[c]]) for c in a]
        difference = _resampled_means(change, random.integers(0, len(change), (repetitions, len(change))), random)
    else:
        means = []
        for clusters in (a, b):
            values = [np.array(list(units.values())) for units in clusters.values()]
            means.append(_resampled_means(values, random.integers(0, len(values), (repetitions, len(values))),
                                          random))
        out[f"bootstrap_sd.{first}"], out[f"bootstrap_sd.{second}"] = means[0].std(ddof=1), means[1].std(ddof=1)
        difference = means[1] - means[0]
    out["change"] = out[f"mean.{second}"] - out[f"mean.{first}"]
    out["ci_low"], out["ci_high"] = np.percentile(difference, [2.5, 97.5])
    out["p"] = min(1, max(1 / repetitions, 2 * min(np.mean(difference <= 0), np.mean(difference >= 0))))
    return {key: float(value) for key, value in out.items()}


def summarize(groups, test):
    """All numbers that a result can contain. groups: {name: {unit: value}}; the first is the reference."""
    out = {}
    for name, units in groups.items():
        x = np.array(list(units.values()))
        out[f"n.{name}"], out[f"mean.{name}"], out[f"median.{name}"] = len(x), x.mean(), np.median(x)
        if len(x) > 1:
            out[f"sem.{name}"] = x.std(ddof=1) / np.sqrt(len(x))
        out.update({f"value.{name}.{unit}": value for unit, value in units.items()})
    if len(groups) == 2:
        (_, a), (_, b) = groups.items()
        if test in PAIRED:
            for unit in a:
                out[f"change.{unit}"] = b[unit] - a[unit]
            a, b = list(a.values()), [b[unit] for unit in a]
        else:
            a, b = list(a.values()), list(b.values())
        out["change"] = np.mean(b) - np.mean(a)
        if test:
            answer = {**PAIRED, **UNPAIRED}[test](a, b)
            out["statistic"], out["p"] = answer.statistic, answer.pvalue
    return {key: float(value) for key, value in out.items()}
