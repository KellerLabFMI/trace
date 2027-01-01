"""The numbers that a result can contain: one value per unit, groups of units, and a test between two groups.

What they mean is stated in the definitions (averages.yaml and tests.yaml). This file only hands over the values.
"""

import numpy as np

from .core import Axis, Data

SUMMARY = ("mean", "median", "standard_error")


def _along(units, name, sizes=False):
    """Values {label: value} as data along an axis."""
    labels = None if sizes else [str(u) for u in units]
    return Data(np.array(list(units.values()), float), [name], {name: Axis(len(units), labels, step=1 if sizes else None)})


def _number(x):
    return float(x.values)


def summarize(library, groups, test=None, **options):
    """groups: {name: {unit: value}}; the first is the reference."""
    out, data = {}, {}
    for name, units in groups.items():
        data[name] = x = _along(units, "unit")
        out[f"n.{name}"] = float(len(units))
        for what in ("mean", "median"):
            out[f"{what}.{name}"] = _number(library.apply(what, None, x, "unit"))
        if len(units) > 1:
            out[f"sem.{name}"] = _number(library.apply("standard_error", None, x, "unit"))
        out.update({f"value.{name}.{unit}": float(value) for unit, value in units.items()})
    if len(groups) == 2:
        first, second = groups
        out["change"] = out[f"mean.{second}"] - out[f"mean.{first}"]
        if test:
            if library.definitions[test].compares == "paired":
                out.update({f"change.{u}": float(groups[second][u] - groups[first][u]) for u in groups[first]})
                data[second] = _along({u: groups[second][u] for u in groups[first]}, "unit")
            out.update(library.compare(test, data, "unit", **options))
    return out


def nested(library, groups, test, **options):
    """groups: {name: {cluster: {unit: value}}}, e.g. cells in animals; the first is the reference."""
    out, data, sizes = {}, {}, []
    order = next(iter(groups.values()))
    for name, clusters in groups.items():
        if library.definitions[test].compares == "paired":
            clusters = {c: {unit: clusters[c][unit] for unit in order[c]} for c in order}
        data[name] = _along({(c, unit): v for c, units in clusters.items() for unit, v in units.items()}, "unit")
        sizes.append(_along({c: len(units) for c, units in clusters.items()}, "cluster", sizes=True))
        out[f"n.{name}"], out[f"clusters.{name}"] = float(data[name].values.size), float(len(clusters))
        out[f"mean.{name}"] = _number(library.apply("mean", None, data[name], "unit"))
        for c, units in clusters.items():
            out[f"value.{name}.{c}"] = _number(library.apply("mean", None, _along(units, "unit"), "unit"))
    first, second = groups
    out["change"] = out[f"mean.{second}"] - out[f"mean.{first}"]
    return {**out, **library.compare(test, data, "unit", sizes, **options)}
