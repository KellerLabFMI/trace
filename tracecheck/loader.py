"""What a loader has to provide, and the tests it has to pass (SPEC, section 3)."""

import copy

import numpy as np

from .fingerprint import value_digest


class Loader:
    """Base class. A lab writes the three methods identify, describe, and read."""

    name = "unnamed loader"
    version = "0"

    def identify(self):
        """{"id": ..., "version": ..., "fingerprint": ... or None}"""
        raise NotImplementedError

    def describe(self):
        """All variables, axes, observations, and their meanings (see examples/made_up.py)."""
        raise NotImplementedError

    def read(self, variable, observation):
        """(values, {axis: labels}). Labels of the time axis can be left out."""
        raise NotImplementedError

    def has(self, variable, observation):
        """Whether this variable exists for this observation."""
        return True


def test_loader(loader):
    """Problems of a loader, as a list of sentences. An empty list means that it passed.

    These tests cannot show that a loader does not analyze (L1). Read its code for that.
    """
    problems = []
    first, description = loader.identify(), loader.describe()
    for key in ("id", "version"):
        if first.get(key) in (None, ""):
            problems.append(f"D1: the dataset has no {key}")
    if loader.identify() != first or loader.describe() != description:
        problems.append("D1: asking twice gives two different answers")
    before = copy.deepcopy(description)
    # A dataset without observations is a table: its variables have one value per member of their axes.
    observations = description.get("observations", {None: {}})
    if not observations:
        problems.append("D3: no observations are listed")
    for prop in {p for o in observations.values() for p in o}:
        if not description.get("properties", {}).get(prop, {}).get("source"):
            problems.append(f"D8: the property {prop} of the observations has no source")
    for variable, about in description.get("variables", {}).items():
        axes = about.get("axes")
        if axes is None:
            problems.append(f"D2: {variable} does not name its axes")
            continue
        for key in ("measures", "unit", "history"):
            meaning = about.get(key)
            if not isinstance(meaning, dict) or not ({"value", "any_of"} & set(meaning)):
                problems.append(f"D4: {variable} does not state: {key}")
            elif not meaning.get("source"):
                problems.append(f"D8: {key} of {variable} has no source")
        for observation in observations:
            if not loader.has(variable, observation):
                continue
            values, labels = loader.read(variable, observation)
            values = np.asarray(values)
            where = f"{variable} of {observation}"
            if values.ndim != len(axes):
                problems.append(f"D2: {where} has {values.ndim} dimensions, but {len(axes)} axes are named")
                continue
            for size, axis in zip(values.shape, axes):
                if axis == "time" and axis not in labels:
                    continue
                if len(labels.get(axis, ())) != size:
                    problems.append(f"D2: {where} has {size} values along {axis}, "
                                    f"but {len(labels.get(axis, ()))} labels")
                elif len(set(labels[axis])) != size:
                    problems.append(f"D3: {where} has repeated labels along {axis}")
            if value_digest(loader.read(variable, observation)[0]) != value_digest(values):
                problems.append(f"D1: reading {where} twice gives different values")
    if loader.describe() != before:
        problems.append("L4: reading changed the description")
    return problems


test_loader.__test__ = False  # not a pytest test
