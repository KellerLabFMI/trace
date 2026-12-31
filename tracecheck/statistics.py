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
