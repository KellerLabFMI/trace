"""Known kinds of errors, introduced into the made-up example on purpose (SPEC K9).

Each entry changes the claim, the stated meanings, or the data. "silent" marks errors that leave
every number of the figure correct, so that only the meanings can reveal them.
An error counts as found if the answer is not "consistent". The checker was written with these
errors in mind, so finding all of them does not show how many new errors it would find.
Run "python -m tests.known_errors" for a summary.
"""

import copy
from pathlib import Path

import yaml

from examples.made_up import MadeUp
from tracecheck import check

CLAIM = yaml.safe_load((Path(__file__).parent.parent / "examples" / "response.yaml").read_text(encoding="utf-8"))


class Changed(MadeUp):
    """The made-up data with a changed description."""

    def __init__(self, change):
        super().__init__()
        self.change = change

    def describe(self):
        description = super().describe()
        self.change(description)
        return description


def run(change_claim=None, change_meanings=None, change_data=None):
    claim = copy.deepcopy(CLAIM)
    if change_claim:
        change_claim(claim)
    loader = Changed(change_meanings or (lambda d: None))
    if change_data:
        change_data(loader)
    return check(claim, loader)


def _set(*path, to):
    def change(tree):
        for key in path[:-1]:
            tree = tree[key]
        tree[path[-1]] = to
    return change


def _unit_cell(claim):
    claim["steps"][-1] = {"mean": {"over": "trial"}}
    claim["compare"] = {"unit": "cell", "test": "paired t"}
    claim["result"] = {"change": 0.2405}


def _swap(description):
    for about in description["observations"].values():
        about["condition"] = {"control": "drug", "drug": "control"}[about["condition"]]


def _drop_animal(claim):
    claim["groups"]["treated"]["animal"] = [f"animal-{i}" for i in range(1, 6)]
    claim["result"] = {"mean.control": 0.251}


# name: (arguments of run, silent)
ERRORS = {
    "wrong number in the figure": ({"change_claim": _set("result", "change", to=0.30)}, False),
    "conditions swapped": ({"change_meanings": _swap}, False),
    "wrong sampling rate": ({"change_meanings": _set("axes", "time", "rate_hz", "value", to=10.0)}, False),
    "event times in the wrong unit": ({"change_meanings": _set("variables", "stimulus", "unit", "value", to="ms")},
                                      False),
    "only half of the cells used": ({"change_claim": _set("axes", to={"cell": {"side": "left"}})}, True),
    "F/F0 stated as dF/F": ({"change_meanings": _set("variables", "activity", "zero_level", "value", to=0)}, True),
    "dF/F in the text": ({"change_claim": _set("text", to=CLAIM["text"].replace("F/F0", "dF/F"))}, True),
    "wrong word for the treatment": ({"change_claim": _set("text", to=CLAIM["text"] + " Anesthetized animals.")},
                                     True),
    "treatment given by the wrong route": (
        {"change_meanings": _set("observations", "rec-2-drug", "route", to="inhaled")}, True),
    "cells counted as independent": ({"change_claim": _unit_cell}, True),
    "paired test without pairs": ({"change_claim": _drop_animal}, True),
    "unpaired test on the same animals": ({"change_claim": _set("compare", "test", to="unpaired t")}, True),
    "conclusion in the wrong direction": (
        {"change_claim": _set("states", to={"greater": "control", "than": "treated"})}, True),
    "excluded recording used": ({"change_meanings": _set("observations", "rec-3-control", "excluded", to="moved")},
                                True),
    "values not divided by the stated median": (
        {"change_data": lambda loader: loader.data["rec-1-drug"].update(
            activity=loader.data["rec-1-drug"]["activity"] * 1.1)}, False),
}

def answers():
    return {name: run(**arguments)["answer"] for name, (arguments, _) in ERRORS.items()}


if __name__ == "__main__":
    results = answers()
    for name, answer in results.items():
        print(f"{answer:12}  {name}{' (numbers agree)' if ERRORS[name][1] else ''}")
    print(f"{sum(a != 'consistent' for a in results.values())} of {len(results)} known errors found")
