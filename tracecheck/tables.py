"""Claims about tables, e.g. one value per gene and cell type, which can come from several datasets (SPEC C6).

A claim about recordings has two groups of observations and one chain of steps. A claim about tables names its
variables and the result of every step, and a later step can use any of them. Steps, definitions, and rules are
the same for both kinds.
"""

import numpy as np

from . import core
from .check import _another_dataset, compare_numbers, load, test_values, trace_labels
from .fingerprint import recording_fingerprint
from .library import Context
from .meanings import Contradiction, Meanings, Unknown

KEYS = {"trace", "panel", "datasets", "use", "missing", "steps", "text", "labels", "states", "result", "tolerance",
        "written_by"}
OPTIONAL = {"trace", "missing", "states"}
MOST_NUMBERS = 2000  # a longer result of a step is not listed in the report


def start(claim, loaders, library):
    """See check._start. There is one loader per dataset."""
    loaders = loaders if isinstance(loaders, (list, tuple)) else [loaders]
    found = {str(x.identify().get("id")): x for x in loaders}
    about = {"dataset": [x.identify() for x in loaders],
             "loader": [{"name": x.name, "version": x.version} for x in loaders]}
    problems = form(claim, library)
    if problems:
        return about, ("cannot tell", problems), None
    own = {}
    for name, wanted in claim["datasets"].items():
        if str(wanted.get("id")) not in found:
            return about, ("cannot tell", [f"no loader gives the dataset {wanted.get('id')}"]), None
        own[name] = found[str(wanted["id"])]
        other = _another_dataset(wanted, own[name].identify())
        if other:
            return about, ("inconsistent", [other]), None
    description = {name: loader.describe() for name, loader in own.items()}
    return about, None, lambda choice: _Tables(claim, own, Meanings(description, choice), library)


def _references(value):
    """The names in the options of a step that stand for values: $name."""
    if isinstance(value, list):
        return [r for v in value for r in _references(v)]
    return [value[1:]] if isinstance(value, str) and value.startswith("$") else []


def _step(step):
    """{name: {definition: options}} as (name, definition, options)."""
    (name, rest), = step.items()
    (definition, options), = rest.items()
    return name, definition, options or {}


def form(claim, library):
    problems = [f"the claim does not state: {key}" for key in sorted(KEYS - OPTIONAL - set(claim))]
    problems += [f"the claim has an unknown entry: {key}" for key in sorted(set(claim) - KEYS)]
    if problems:
        return problems
    known = set()
    for name, use in claim["use"].items():
        if not {"dataset", "variable"} <= set(use) <= {"dataset", "variable", "axes"}:
            problems.append(f"use.{name} has the form {{dataset: ..., variable: ..., axes: ...}}")
        elif use["dataset"] not in claim["datasets"]:
            problems.append(f"use.{name}: the dataset {use['dataset']} is not listed under datasets")
        known.add(name)
    for step in claim["steps"]:
        try:
            name, definition, options = _step(step)
        except (AttributeError, ValueError, TypeError):
            problems.append(f"a step has the form {{name: {{definition: options}}}}: {step}")
            continue
        if name in known or "." in name:
            problems.append(f"the name {name} is used twice, or contains a dot")
        if definition not in library.definitions:
            problems.append(f"unknown definition: {definition}")
            continue
        try:
            library.definitions[definition].bind(options)
        except (TypeError, ValueError) as error:
            problems.append(f"{definition}: {error}")
        problems += [f"{name} uses {r}, which no earlier step gives" for v in options.values() for r in _references(v)
                     if r not in known]
        gives = library.definitions[definition].about.get("gives")
        known |= {f"{name}.{g}" for g in gives} if gives else {name}
    if claim.get("missing", "skip") != "skip":
        problems.append(f"unknown treatment of missing values: {claim['missing']}")
    if not isinstance(claim["written_by"], dict) or "saw_code" not in claim["written_by"]:
        problems.append("the claim does not state: written_by.saw_code")
    if not claim["result"]:
        problems.append("the claim has no result to compare with")
    if not {"absolute", "relative"} & set(claim["tolerance"]):
        problems.append("the claim does not state: tolerance.absolute or tolerance.relative")
    return problems


def definitions(claim):
    return {_step(step)[1] for step in claim["steps"]}


class _Tables:
    """One computation of the claim, under one interpretation of the meanings."""

    def __init__(self, claim, loaders, meanings, library):
        self.claim, self.loaders, self.meanings, self.library = claim, loaders, meanings, library
        self.remarks, self.differences = [], []

    def fingerprints(self):
        used = {}
        for use in self.claim["use"].values():
            used.setdefault(use["dataset"], set()).add(use["variable"])
        return {name: recording_fingerprint(self.loaders[name], None, sorted(variables))
                for name, variables in used.items()}

    def go(self):
        values = {name: self._load(name, use) for name, use in self.claim["use"].items()}
        wrong, unclear = trace_labels(self.meanings, self.claim["text"], self.claim["labels"], self.remarks)
        unclear += self._untraced()
        computed = {}
        for step in self.claim["steps"]:
            name, definition, options = _step(step)
            given = {key: self._resolve(value, values) for key, value in options.items()}
            result = self.library.apply(definition, Context(self.meanings, None), **given)
            self._independent(name, definition, given)
            gives = self.library.definitions[definition].about.get("gives")
            found = {f"{name}.{g}": x for g, x in zip(gives, result, strict=True)} if gives else {name: result}
            values.update(found)
            for key, x in found.items():
                computed.update(_numbers(key, x))
        comparison, differs, unknown = compare_numbers(self.claim, computed)
        reasons, unclear = wrong + differs + self._states(computed), unclear + unknown
        return {"answer": "inconsistent" if reasons else "cannot tell" if unclear else "consistent",
                "reasons": reasons or unclear, "comparison": comparison, "computed": computed}

    def _load(self, name, use):
        m, variable = self.meanings.part(use["dataset"]), use["variable"]
        for key in ("measures", "unit", "history"):
            m.get("variables", variable, key)
        values, labels = self.loaders[use["dataset"]].read(variable, None)
        x = load(m, np.asarray(values), dict(labels), variable, use.get("axes", {}), "missing" in self.claim,
                 f" in {use['dataset']}")
        test_values(m, variable, x, use["dataset"], "missing" in self.claim)
        return x

    def _resolve(self, value, values):
        if isinstance(value, list):
            return [self._resolve(v, values) for v in value]
        return values[value[1:]] if _references(value) else value

    def _untraced(self):
        """Every variable, and every restriction to a part of the data, has to be named in the text."""
        targets = set(self.claim["labels"].values())
        needed = []
        for use in self.claim["use"].values():
            needed.append(f"{use['dataset']}.variables.{use['variable']}")
            needed += [f"{use['dataset']}.axes.{axis}.selections.{prop}={one}"
                       for axis, wanted in use.get("axes", {}).items() for prop, value in wanted.items()
                       for one in (value if isinstance(value, list) else [value])]
        return [f"no word of the text is traced to {target}" for target in dict.fromkeys(needed) if target not in targets]

    def _independent(self, name, definition, given):
        """A test that treats the members of an axis as independent says so, next to what the meanings state."""
        argument = self.library.definitions[definition].about.get("independent")
        if argument:
            axis, stated = given[argument], []
            for dataset in self.claim["datasets"]:
                m = self.meanings.part(dataset)
                if m.has("axes", axis, "independent"):
                    stated.append(f"{dataset}: {m.get('axes', axis, 'independent')}")
            self.remarks.append(f"{name} treats every {axis} as independent. Stated about this: "
                                f"{'; '.join(stated) or 'nothing'}")

    def _states(self, computed):
        """What the text concludes: [{larger: number or name, than: number or name}]."""
        wrong = []
        for one in self.claim.get("states", []):
            pair = []
            for key in (one["larger"], one["than"]):
                if isinstance(key, str) and key not in computed:
                    raise Unknown(f"the text compares {key}, which the claim does not compute")
                pair.append(computed[key] if isinstance(key, str) else key)
            if not pair[0] > pair[1]:
                wrong.append(f"the text states that {one['larger']} is larger than {one['than']}, but it is not")
        return wrong


def _numbers(name, x):
    """The result of a step as numbers with names: name, or name.label for every member of its axes."""
    if not isinstance(x, core.Data):
        return {name: float(x)}
    if x.values.size > MOST_NUMBERS or x.values.dtype.kind not in "biuf" or any(
            x.about[axis].labels is None for axis in x.axes):
        return {}
    labels = [list(map(str, x.about[axis].labels)) for axis in x.axes]
    if any(len(set(own)) < len(own) for own in labels):
        raise Contradiction(f"{name} has repeated labels")
    return {".".join([name, *(own[i] for own, i in zip(labels, place))]): float(v)
            for place, v in np.ndenumerate(x.values)}
