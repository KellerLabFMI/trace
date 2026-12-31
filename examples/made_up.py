"""A loader for made-up data, to show what a loader provides and to test the checker.

Six animals were recorded under control and treated conditions. The activity is F/F0, so it
is 1 at baseline. Every recording has 12 cells and 8 stimuli. The treatment doubles the response.
"""

import numpy as np

from tracecheck import Loader

RATE = 20.0
SECONDS = 60


def meaning(value, source="written by the program that made the data", confirmed_by="made-up person"):
    return {"value": value, "source": source, "confirmed_by": confirmed_by}


class MadeUp(Loader):
    name, version = "examples.made_up", "1"

    def __init__(self, seed=0):
        random = np.random.default_rng(seed)
        self.data, self.about = {}, {}
        for a in range(6):
            for order, condition in enumerate(["control", "drug"], 1):
                name = f"rec-{a + 1}-{condition}"
                time = np.arange(int(SECONDS * RATE)) / RATE
                shared = random.normal(0, 0.03, time.size)
                activity = 1 + shared * (1 + (condition == "drug")) + random.normal(0, 0.05, (12, time.size))
                events = 5.0 + 6.5 * np.arange(8)
                for event in events:
                    on = (time >= event) & (time < event + 1)
                    activity[:, on] += (0.2 + 0.02 * a) * (2 if condition == "drug" else 1)
                activity /= np.median(activity, axis=1, keepdims=True)
                self.data[name] = {"activity": activity, "stamps": time * 1000, "stimulus": events}
                self.about[name] = {"animal": f"animal-{a + 1}", "condition": condition, "order": order,
                                    "route": "injected" if condition == "drug" else "none", "room": "A"}

    def cells(self, observation):
        return [f"{self.about[observation]['animal']}-cell-{i + 1}" for i in range(12)]

    def identify(self):
        return {"id": "example-0001", "version": 1, "fingerprint": None}

    def describe(self):
        source = {"source": "entered by a person", "confirmed_by": "made-up person"}
        return {
            "design": {"independent_unit": meaning("animal", "entered by a person")},
            "variables": {
                "activity": {
                    "axes": ["cell", "time"], "measures": meaning("fluorescence"), "unit": meaning("1"),
                    "zero_level": meaning(1), "missing": meaning(False),
                    "history": meaning(["divide by median over time"]),
                    "expect": [{"statistic": "median", "over": "time", "is": 1, "within": 0.001}],
                    "names": ["activity", "F/F0"], "misreadings": ["dF/F", "firing rate"],
                },
                "stamps": {"axes": ["time"], "measures": meaning("time"), "unit": meaning("ms"),
                           "history": meaning([])},
                "stimulus": {"axes": ["event"], "measures": meaning("event times"), "unit": meaning("s"),
                             "history": meaning([]), "names": ["stimulus", "stimulus onset"]},
            },
            "axes": {
                "time": {"rate_hz": meaning(RATE), "zero": meaning("start of the recording"), "stamps": "stamps"},
                "cell": {"names": ["cells"], "members_meaning": meaning("position in the image"),
                         "selections": {"side=left": {"names": ["cells on the left"]}},
                         "members": {cell: {"side": "left" if i < 6 else "right"}
                                     for name in self.about for i, cell in enumerate(self.cells(name))}},
            },
            "conditions": {
                "control": {"names": ["control"], "misreadings": []},
                "drug": {"names": ["treated"], "misreadings": ["anesthetized"], "requires": {"route": "injected"}},
            },
            "properties": {p: dict(source) for p in ("animal", "condition", "order", "route", "room")},
            "observations": {name: dict(about) for name, about in self.about.items()},
        }

    def read(self, variable, observation):
        labels = {"activity": {"cell": self.cells(observation)}, "stamps": {},
                  "stimulus": {"event": [f"e{i}" for i in range(8)]}}[variable]
        return self.data[observation][variable], labels


def load():
    return MadeUp()
