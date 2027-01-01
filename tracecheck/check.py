"""The checker: is a claim consistent with a dataset and its stated meanings? (SPEC, section 5)"""

import re
from fnmatch import fnmatch

import numpy as np

from . import __version__
from .fingerprint import recording_fingerprint
from .core import join
from .library import Context, Library, as_data
from .meanings import Ambiguous, Contradiction, Meanings, Missing, Unknown
from .statistics import SUMMARY, nested, summarize

MAX_INTERPRETATIONS = 64
SMALL_WORDS = set("a after all an and are as at before between by during each for from had has have in into is it its of "
                  "on or per than that the their these this to was were which while with within without".split())
CLAIM_KEYS = {"trace", "panel", "dataset", "use", "where", "groups", "pick", "axes", "missing", "steps",
              "compare", "text", "labels", "states", "result", "tolerance", "written_by"}
REQUIRED = {"panel", "dataset", "use", "groups", "steps", "compare", "text", "labels", "result",
            "tolerance", "written_by"}


def check(claim, loader, library=None):
    """Return the report of a check as a dict. Its "answer" is consistent, inconsistent, or cannot tell."""
    library = library or Library()
    if "datasets" in claim:  # a claim about tables (tables.py)
        from .tables import start
    else:
        start = _start
    about, problems, prepare = start(claim, loader, library)
    report = {"answer": None, "reasons": [], "panel": claim.get("panel"), **about, "checker": __version__,
              "written_by": claim.get("written_by"), "interpretations": []}

    def finish(answer, reasons):
        report["answer"], report["reasons"] = answer, list(dict.fromkeys(reasons))
        return report

    if problems:
        return finish(*problems)
    report["definitions"] = {n: library.definitions[n].state() for n in _definitions(claim, library)}

    # The claim is computed once for every combination of values that the stated meanings allow.
    todo, results = [{}], []
    while todo:
        choice = todo.pop()
        run = prepare(choice)
        try:
            outcome = run.go()
        except Ambiguous as question:
            todo += [{**choice, question.path: option} for option in question.options]
            if len(todo) + len(results) > MAX_INTERPRETATIONS:
                return finish("cannot tell", [f"more than {MAX_INTERPRETATIONS} interpretations are possible"])
            continue
        except Contradiction as error:
            outcome = {"answer": "inconsistent", "reasons": [str(error)]}
        except Missing as error:
            outcome = {"answer": "cannot tell", "reasons": [f"not stated: {error}"]}
        except Unknown as error:
            outcome = {"answer": "cannot tell", "reasons": [str(error)]}
        results.append({"assumes": choice, **outcome, "used": run.meanings.used, "differences": run.differences,
                        "remarks": run.remarks, "fingerprints": run.fingerprints})

    answers = {r["answer"] for r in results}
    if len(answers) == 1:
        answer, reasons = answers.pop(), [x for r in results for x in r["reasons"]]
    else:
        answer = "cannot tell"
        open_questions = sorted({path for r in results for path in r["assumes"]})
        reasons = [f"the answer depends on the interpretation of: {', '.join(open_questions)}"]
        reasons += [x for r in results if r["answer"] == "cannot tell" for x in r["reasons"]]
    best = next((r for r in results if r["answer"] == answer), results[0])
    used = {}
    for r in results:
        used.update(r["used"])
    report["meanings"] = used
    report["unconfirmed"] = sorted(path for path, m in used.items() if not m["confirmed_by"])
    report["differences"] = best["differences"]
    report["remarks"] = best["remarks"]
    report["comparison"] = best.get("comparison", [])
    report["computed"] = best.get("computed", {})
    report["recordings"] = best["fingerprints"]()
    if len(results) > 1:
        report["interpretations"] = [{k: r[k] for k in ("assumes", "answer", "reasons")} for r in results]
    return finish(answer, reasons)


def _used(claim):
    """The definitions that a claim names, and those of the numbers that every result can contain."""
    names = {next(iter(step)) for step in claim["steps"]} - {"join"}
    return names | set(SUMMARY) | ({claim["compare"]["test"]} if claim["compare"].get("test") else set())


def _options(claim):
    """What a claim states for its test, besides its name and units (e.g., the number of repetitions)."""
    return {k: v for k, v in claim["compare"].items() if k not in ("unit", "test", "within")}


def _start(claim, loader, library):
    """What the report says about the dataset, what rules out a computation, and how to prepare one."""
    identity, description = loader.identify(), loader.describe()
    about = {"dataset": identity, "loader": {"name": loader.name, "version": loader.version}}
    problems = _form(claim, library)
    if problems:
        return about, ("cannot tell", problems), None
    other = _another_dataset(claim["dataset"], identity)
    return about, ("inconsistent", [other]) if other else None, lambda choice: _Run(
        claim, loader, Meanings(description, choice), library)


def _another_dataset(wanted, identity):
    for key in ("id", "version"):
        if str(wanted.get(key)) != str(identity.get(key)):
            return f"the claim is about {key} {wanted.get(key)}, but the loader gives {identity.get(key)}"
    return None


def _definitions(claim, library):
    if "datasets" in claim:
        from .tables import definitions
        names = definitions(claim)
    else:
        names = _used(claim)
    return sorted(set().union(*(library.uses(name) for name in names)))


def _form(claim, library):
    """Problems with the form of a claim."""
    problems = [f"the claim does not state: {key}" for key in sorted(REQUIRED - set(claim))]
    problems += [f"the claim has an unknown entry: {key}" for key in sorted(set(claim) - CLAIM_KEYS)]
    if problems:
        return problems
    for step in claim["steps"]:
        if not isinstance(step, dict) or len(step) != 1:
            problems.append(f"a step has to name one definition: {step}")
            continue
        (name, options), = step.items()
        if name == "join":
            if set(options or {}) != {"over", "per"} or options["over"] != "recording" or not isinstance(
                    options["per"], list) or claim["compare"].get("unit") == "recording":
                problems.append("join has the form {over: recording, per: [properties]}, and needs a larger unit")
            continue
        if name not in library.definitions:
            problems.append(f"unknown definition: {name}")
            continue
        try:
            definition = library.definitions[name]
            definition.bind({definition.names[0]: None, **(options or {})})
        except TypeError as error:
            problems.append(f"{name}: {error}")
        if (options or {}).get("over") == "recording" and (name not in ("mean", "median") or step is not claim["steps"][-1]):
            problems.append("averaging over recordings has to be a mean or median, and the last step")
    test = claim["compare"].get("test")
    if test and (test not in library.definitions or not library.definitions[test].compares):
        problems.append(f"unknown test: {test}")
    elif test:
        about = library.definitions[test]
        if about.about.get("nested") and "within" not in claim["compare"]:
            problems.append("the claim does not state: compare.within")
        try:
            about.bind({**dict.fromkeys(("a", "b", "over", *(["sizes"] if about.about.get("nested") else []))),
                        **_options(claim)})
        except TypeError as error:
            problems.append(f"compare.{test}: {error}")
    elif _options(claim):
        problems.append(f"options of a test, but no test: {', '.join(_options(claim))}")
    if claim.get("missing", "skip") != "skip":
        problems.append(f"unknown treatment of missing values: {claim['missing']}")
    if test and len(claim["groups"]) != 2:
        problems.append("a test needs two groups")
    if "unit" not in claim["compare"]:
        problems.append("the claim does not state: compare.unit")
    if not isinstance(claim["written_by"], dict) or "saw_code" not in claim["written_by"]:
        problems.append("the claim does not state: written_by.saw_code")
    if not claim["result"]:
        problems.append("the claim has no result to compare with")
    if not {"absolute", "relative"} & set(claim["tolerance"]):
        problems.append("the claim does not state: tolerance.absolute or tolerance.relative")
    return problems


class _Run:
    """One computation of the claim, under one interpretation of the meanings."""

    def __init__(self, claim, loader, meanings, library):
        self.claim, self.loader, self.meanings, self.library = claim, loader, meanings, library
        self.remarks = []  # listed for the reader, they don't change the answer
        self.differences, self.recordings, self.members = [], {}, {}

    def fingerprints(self):
        return {o: recording_fingerprint(self.loader, o, self.recordings["variables"])
                for o in self.recordings.get("names", [])}

    def go(self):
        self._needs()
        groups = self._select()
        self._independent()
        self._test_meanings(groups)
        self.differences = self._differences(groups)
        reasons, unclear = self._words(groups)
        values = {name: self._units(name, observations) for name, observations in groups.items()}
        test = self.claim["compare"].get("test")
        if self._nested():
            values = self._nest(groups, values)
            computed = nested(self.library, values, test, **_options(self.claim))
            # from here on, a unit is a cluster (e.g., an animal) with the mean of its values
            values = {g: {c: computed[f"value.{g}.{c}"] for c in clusters} for g, clusters in values.items()}
        else:
            self._statistics_rules(values)
            computed = summarize(self.library, values, test, **_options(self.claim))
        comparison, wrong, unknown = compare_numbers(self.claim, computed)
        reasons += wrong + self._states(values, computed)
        unclear += unknown
        answer = "inconsistent" if reasons else "cannot tell" if unclear else "consistent"
        return {"answer": answer, "reasons": reasons or unclear, "comparison": comparison, "computed": computed}

    # ---- meanings -------------------------------------------------------------------------

    def _needs(self):
        """Name all missing meanings at once."""
        variable = self.claim["use"]
        if not self.meanings.has("variables", variable):
            raise Missing(f"variables.{variable}")
        needed = [("variables", variable, key) for key in ("axes", "measures", "unit", "history")]
        needed.append(("design", "independent_unit"))
        for step in self.claim["steps"]:
            (name, options), = step.items()
            if name == "join":
                continue
            needed += self.library.needs(name, options or {})
        missing = [".".join(path) for path in dict.fromkeys(needed) if not self.meanings.has(*path)]
        if missing:
            raise Missing(", ".join(missing))
        for path in needed:
            if path[-1] != "axes" and "property" not in self.meanings.plain(*path):
                self.meanings.get(*path)

    def _matches(self, observation, wanted):
        """Whether an observation has the wanted properties. Missing properties are an error."""
        for prop, value in wanted.items():
            stated = self.meanings.observation(observation, prop)
            if stated not in (value if isinstance(value, list) else [value]):
                return False
        return True

    def _select(self):
        names = [o for o in self.meanings.plain("observations", default={})
                 if self._matches(o, self.claim.get("where", {}))]
        groups = {g: [o for o in names if self._matches(o, wanted)] for g, wanted in self.claim["groups"].items()}
        groups = {g: self._pick(g, groups) for g in groups}
        for group, observations in groups.items():
            if not observations:
                raise Contradiction(f"no observation belongs to the group {group}")
            for o in observations:
                reason = self.meanings.plain("observations", o, "excluded")
                if reason:
                    raise Contradiction(f"{o} is used, but is stated to be excluded")
        members = [o for observations in groups.values() for o in observations]
        if len(set(members)) < len(members):
            raise Contradiction("the same observation belongs to two groups")
        self.recordings = {"names": members, "variables": [self.claim["use"]]}
        return groups

    def _pick(self, group, groups):
        """One observation per unit, e.g. {last_by: date, before: treated, within: animal}."""
        rule = self.claim.get("pick", {}).get(group)
        if not rule:
            return groups[group]
        unknown = set(rule) - {"first_by", "last_by", "before", "after", "within"}
        if unknown or ("first_by" in rule) == ("last_by" in rule) or "within" not in rule:
            raise Unknown(f"pick.{group} needs within, and either first_by or last_by")
        by, within = rule.get("first_by", rule.get("last_by")), rule["within"]

        def place(o):
            return self.meanings.observation(o, by)

        picked = []
        for unit in dict.fromkeys(self.meanings.observation(o, within) for o in groups[group]):
            own = [o for o in groups[group] if self.meanings.observation(o, within) == unit]
            for word, sign in (("before", 1), ("after", -1)):
                if word in rule:
                    others = [place(o) for o in groups[rule[word]] if self.meanings.observation(o, within) == unit]
                    if not others:
                        own = []
                        break
                    limit = min(others) if sign == 1 else max(others)
                    own = [o for o in own if (place(o) < limit if sign == 1 else place(o) > limit)]
            if own:
                picked.append((min if "first_by" in rule else max)(own, key=place))
        return picked

    def _read(self, variable, observation):
        if not self.loader.has(variable, observation):
            raise Missing(f"{variable} for {observation}")
        values, labels = self.loader.read(variable, observation)
        return np.asarray(values), dict(labels)

    def _load(self, observation):
        """The values of the variable of the claim, for the labels that the claim selects."""
        variable = self.claim["use"]
        return load(self.meanings, *self._read(variable, observation), variable, self.claim.get("axes", {}),
                    "missing" in self.claim, f" in {observation}")

    def _test_meanings(self, groups):
        """Test the meanings on the values, before anything is computed (K4)."""
        variable, m = self.claim["use"], self.meanings
        centers = []
        for observation in [o for g in groups.values() for o in g]:
            data = self._load(observation)
            test_values(m, variable, data, observation, "missing" in self.claim)
            centers.append(np.nanmedian(data.values))
            self._test_time(observation, data)
        # A ratio to a baseline lies around 1, and a relative change around 0.
        if m.has("variables", variable, "zero_level") and m.get("variables", variable, "unit") == "1":
            zero = m.get("variables", variable, "zero_level")
            if zero in (0, 1) and abs(np.median(centers) - zero) > abs(np.median(centers) - (1 - zero)):
                raise Contradiction(f"{variable} is stated to be {zero} at baseline, "
                                    f"but its values lie around {np.median(centers):.3g}")

    def _test_time(self, observation, data):
        """Compare the stated sampling rate with the time stamps and the stated duration."""
        m = self.meanings
        if "time" not in data.axes or not m.has("axes", "time", "rate_hz"):
            return
        rate, size = m.get("axes", "time", "rate_hz"), data.values.shape[data.axis("time")]
        # Traces that share the time axis have one value per sample, unless they state their own rate.
        for trace, own in m.plain("axes", "time", "shared_by", default={}).items():
            if self.loader.has(trace, observation):
                length = self._read(trace, observation)[0].size
                if own:
                    own_rate = m.get("axes", "time", "shared_by", trace, "rate_hz")
                    if abs(length / own_rate - size / rate) > 1 / min(rate, own_rate):
                        raise Contradiction(f"{trace} of {observation} lasts {length / own_rate:g} s at its stated "
                                            f"{own_rate:g} samples/s, but {self.claim['use']} lasts {size / rate:g} s")
                elif length != size:
                    raise Contradiction(f"{trace} of {observation} has {length} samples, but {self.claim['use']} "
                                        f"has {size}, and no rate of its own is stated")
        stamps = m.plain("axes", "time", "stamps")
        if stamps and self.loader.has(stamps, observation):
            unit = m.get("variables", stamps, "unit")
            if unit == "samples":  # sample numbers of another recording, whose rate has to be stated
                per_second = m.get_for(observation, "variables", stamps, "samples_per_s")
            elif unit in ("s", "ms"):
                per_second = {"s": 1, "ms": 1000}[unit]
            else:
                raise Unknown(f"the unit of {stamps} is {unit}, but has to be s, ms, or samples")
            times = self._read(stamps, observation)[0].astype(float) / per_second
            if len(times) != size:
                raise Contradiction(f"{observation} has {size} samples, but {len(times)} time stamps")
            back = int(np.sum(np.diff(times) <= 0))
            if back:
                self.remarks.append(f"the time stamps of {observation} do not increase in {back} places")
            found = 1 / np.median(np.diff(times))  # the median, because recordings can have gaps
            if abs(found / rate - 1) > 0.01:
                raise Contradiction(f"the rate is stated as {rate:g} samples/s, "
                                    f"but the time stamps of {observation} give {found:.4g}")

    # ---- words and conditions -------------------------------------------------------------

    def _differences(self, groups):
        """Recorded properties that differ between the groups (K5). They are listed, not judged."""
        if len(groups) < 2:
            return []
        intended = {prop for wanted in self.claim["groups"].values() for prop in wanted}
        observations = self.meanings.plain("observations")
        props = dict.fromkeys(p for g in groups.values() for o in g for p in observations[o])
        found = []
        for prop in props:
            if prop in intended:
                continue
            sets = {g: sorted({_show(observations[o].get(prop, "not stated")) for o in names})
                    for g, names in groups.items()}
            first, *others = sets.values()
            if any(first != other for other in others):
                found.append({"property": prop, **{g: s if len(s) <= 6 else s[:6] + [f"and {len(s) - 6} more"]
                                                   for g, s in sets.items()}})
        return found

    def _words(self, groups):
        """Trace the words of the text to meanings (K5)."""
        text, labels, m = self.claim["text"], self.claim["labels"], self.meanings
        wrong, unclear = trace_labels(m, text, labels, self.remarks)
        # every condition and the variable have to be named in the text
        conditions = {m.observation(o, "condition") for names in groups.values() for o in names
                      if any("condition" in w for w in self.claim["groups"].values())}
        needed = [f"conditions.{c}" for c in sorted(conditions)] + [f"variables.{self.claim['use']}"]
        needed += [f"states.{step['while']['state']}" for step in self.claim["steps"] if "while" in step]
        unclear += [f"no word of the text is traced to {target}" for target in needed
                    if target not in labels.values()]
        # every restriction to a part of the data has to be named as well
        parts = [(f"axes.{axis}", wanted) for axis, wanted in self.claim.get("axes", {}).items()]
        parts += [(f"properties.{prop}", {prop: value}) for prop, value in self.claim.get("where", {}).items()]
        parts += [(f"axes.{step['correlate']['between']}", step["correlate"]["across"]) for step in self.claim["steps"]
                  if (step.get("correlate") or {}).get("across")]
        for place, wanted in parts:
            for prop, value in wanted.items():
                for one in value if isinstance(value, list) else [value]:
                    if f"{place}.selections.{prop}={one}" not in labels.values():
                        unclear.append(f"the text does not say that only data with {prop} {one} are used "
                                       f"(no label for {place}.selections.{prop}={one})")
        for target in needed:
            for word in m.plain(*target.split("."), "misreadings", default=[]):
                if _contains(text, word) and word not in labels:
                    wrong.append(f"the text contains {word!r}, a known misreading of {target}")
        for condition in conditions:
            for prop, value in m.plain("conditions", condition, "requires", default={}).items():
                for o in [o for names in groups.values() for o in names]:
                    if m.observation(o, "condition") == condition and m.observation(o, prop) != value:
                        wrong.append(f"{condition} requires {prop} {value}, but {o} has "
                                     f"{m.observation(o, prop)}")
        return wrong, unclear

    # ---- computation ----------------------------------------------------------------------

    def _units(self, group, observations):
        """One value per unit of the statistics."""
        unit, m = self.claim["compare"]["unit"], self.meanings
        steps, collected = [next(iter(step.items())) for step in self.claim["steps"]], {}
        joined = next((i for i, (name, _) in enumerate(steps) if name == "join"), None)

        def compute(data, observation, steps):
            context = Context(m, lambda variable: self._read(variable, observation), observation)
            for name, options in steps:
                if (options or {}).get("over") != "recording":  # done below, when all recordings have been computed
                    data = self.library.apply(name, context, data, **(options or {}))
            return data

        if joined is None:
            pieces = ((o, compute(self._load(o), o, steps)) for o in observations)
        else:
            together = {}
            for o in observations:
                key = tuple(m.observation(o, prop) for prop in (unit, *steps[joined][1]["per"]))
                together.setdefault(key, []).append(o)
            pieces = ((own[0], compute(join([compute(self._load(o), o, steps[:joined]) for o in own], "time"),
                                       None, steps[joined + 1:])) for own in together.values())
        for observation, data in pieces:
            if data.values.ndim == 0:
                key = observation if unit == "recording" else m.observation(observation, unit)
                self.members[observation] = [str(key)]
                collected.setdefault(str(key), []).append(float(data.values))
            elif data.axes == [unit]:
                self.members[observation] = [str(label) for label in data.labels[unit]]
                for i, value in enumerate(data.values):
                    collected.setdefault(str(data.labels[unit][i]), []).append(float(value))
            else:
                raise Unknown(f"after all steps, the data still have the axes {data.axes}, "
                              f"but one value per {unit} is needed")
        across = [s for s in self.claim["steps"] if (next(iter(s.values())) or {}).get("over") == "recording"]
        if any(len(values) > 1 for values in collected.values()) and not across:
            raise Unknown(f"some {unit}s of the group {group} have several recordings, "
                          "and the claim does not state how they are combined")
        function = np.median if across and "median" in across[0] else np.mean
        return {key: float(function(values)) for key, values in collected.items()}

    def _nest(self, groups, values):
        """Sort the units into the clusters that contain them, e.g. cells into animals."""
        test, within = self.claim["compare"]["test"], self.claim["compare"]["within"]
        independent = self.meanings.get("design", "independent_unit")
        out, owners = {}, {}
        for group, observations in groups.items():
            out[group] = {}
            for o in observations:
                cluster = str(self.meanings.observation(o, within))
                owner = str(self.meanings.observation(o, independent))
                owners.setdefault(group, {}).setdefault(owner, set()).add(cluster)
                for unit in self.members[o]:
                    if any(unit in units for c, units in out[group].items() if c != cluster):
                        raise Contradiction(f"{unit} belongs to more than one {within}")
                    out[group].setdefault(cluster, {})[unit] = values[group][unit]
            several = [owner for owner, clusters in owners[group].items() if len(clusters) > 1]
            if within != independent and several:
                raise Contradiction(f"the test treats every {within} as independent, but {several[0]} has several, "
                                    f"and the independent unit is stated to be the {independent}")
            if len(out[group]) < 2:
                raise Contradiction(f"a test needs at least two {within}s in each group")
        first, second = out.values()
        if self.library.definitions[test].compares == "paired":
            if {c: set(u) for c, u in first.items()} != {c: set(u) for c, u in second.items()}:
                raise Contradiction("a paired test needs the same units in both groups")
        else:
            both = set.intersection(*(set(o) for o in owners.values()))
            if both:
                raise Contradiction(f"an unpaired test needs different {independent}s in the two groups. "
                                    f"In both of them: {', '.join(sorted(both))}")
        return out

    def _nested(self):
        test = self.claim["compare"].get("test")
        return bool(test and self.library.definitions[test].about.get("nested"))

    def _independent(self):
        unit, independent = self.claim["compare"]["unit"], self.meanings.get("design", "independent_unit")
        if self._nested():
            return  # checked in _nest
        if self.claim["compare"].get("test") and unit != independent:
            raise Contradiction(f"the test treats every {unit} as independent, "
                                f"but the independent unit is stated to be the {independent}")

    def _statistics_rules(self, values):
        test, unit = self.claim["compare"].get("test"), self.claim["compare"]["unit"]
        if len(values) == 2 and test:
            first, second = (set(v) for v in values.values())
            kind = self.library.definitions[test].compares
            if kind == "paired" and first != second:
                raise Contradiction(f"a paired test needs every {unit} in both groups. "
                                    f"In only one of them: {', '.join(sorted(first ^ second))}")
            if kind == "unpaired" and first & second:
                raise Contradiction(f"an unpaired test needs different {unit}s in the two groups. "
                                    f"In both of them: {', '.join(sorted(first & second))}")
            if min(len(first), len(second)) < 2:
                raise Contradiction(f"a test needs at least two {unit}s in each group")

    def _states(self, values, computed):
        """Compare what the text concludes with the recomputed numbers."""
        states, wrong = self.claim.get("states", {}), []
        if "greater" in states:
            high, low = states["greater"], states["than"]
            if not computed[f"mean.{high}"] > computed[f"mean.{low}"]:
                wrong.append(f"the text states that {high} is greater than {low}, but it is not")
            if states.get("in_every_unit"):
                against = [u for u in values[high] if not values[high][u] > values[low].get(u, np.inf)]
                if against:
                    wrong.append(f"the text states a difference in every unit, but not in: {', '.join(against)}")
        if "p_below" in states and not computed.get("p", np.inf) < states["p_below"]:
            wrong.append(f"the text states p < {states['p_below']}, but p is {computed.get('p', np.nan):.3g}")
        return wrong


def load(m, values, labels, variable, chosen_axes, skip_missing, where=""):
    """The values of a variable, for the labels that the claim selects."""
    values = values.astype(float)
    axes = list(m.plain("variables", variable, "axes"))
    for axis, size in zip(axes, values.shape):
        if m.has("axes", axis, "size") and m.get("axes", axis, "size") != size:
            raise Contradiction(f"{variable} should have {m.get('axes', axis, 'size')} values along {axis}, "
                                f"but has {size}{where}")
    for axis, wanted in chosen_axes.items():
        if axis not in axes:
            raise Unknown(f"{variable} has no axis {axis}")
        chosen = []
        for i, label in enumerate(labels[axis]):
            stated = m.plain("axes", axis, "members", label, default={})
            for prop, value in wanted.items():
                if prop not in stated:
                    raise Missing(f"axes.{axis}.members.{label}.{prop}")
                if stated[prop] not in (value if isinstance(value, list) else [value]):
                    break
            else:
                chosen.append(i)
        if wanted:
            m.get("axes", axis, "members_meaning")
        if not chosen:
            raise Contradiction(f"no {axis} has the properties {wanted}")
        values = np.take(values, chosen, axis=axes.index(axis))
        labels[axis] = [labels[axis][i] for i in chosen]
    zero = m.get("variables", variable, "zero_level") if m.has("variables", variable, "zero_level") else None
    return as_data(m, variable, values, labels, zero_level=zero, skip_missing=skip_missing,
                   history=list(m.get("variables", variable, "history")))


def test_values(m, variable, data, where, skip_missing):
    """Test the stated meanings of a variable on its values (K4)."""
    gaps = np.isnan(data.values)
    if gaps.any():
        if not m.has("variables", variable, "missing"):
            raise Missing(f"variables.{variable}.missing (there are missing values in {where})")
        if not m.get("variables", variable, "missing"):
            raise Contradiction(f"{variable} is stated to have no missing values, but {where} has some")
        if not skip_missing:
            raise Unknown(f"{where} has missing values, and the claim does not state how they are treated")
    for rule in m.plain("variables", variable).get("expect", []):
        _expect(rule, data, f"{variable} of {where}")


def _expect(rule, data, where):
    """A property that the values must have, e.g. {statistic: median, over: time, is: 1, within: 0.01}."""
    functions = {"median": np.nanmedian, "mean": np.nanmean, "min": np.nanmin, "max": np.nanmax}
    x = functions[rule["statistic"]](data.values, axis=data.axis(rule["over"]) if rule.get("over") else None)
    far = np.abs(x - rule["is"]) > rule["within"]
    if np.any(far):
        raise Contradiction(f"the {rule['statistic']} of {where} should be {rule['is']}, "
                            f"but is {float(np.ravel(x)[np.ravel(far)][0]):.4g}")


def trace_labels(m, text, labels, remarks):
    """Trace the words of a text to the meanings that they stand for (K5)."""
    wrong, unclear = [], []
    words = _words_without_label(text, labels)
    if words:
        remarks.append(f"words of the text without a label: {', '.join(words)}")
    for phrase, target in labels.items():
        if not _contains(text, phrase):
            unclear.append(f"the label {phrase!r} does not occur in the text")
            continue
        about = m.plain(*target.split("."))
        if not isinstance(about, dict):
            unclear.append(f"the label {phrase!r} refers to {target}, which is not stated")
            continue
        if phrase.lower() in map(str.lower, about.get("misreadings", [])):
            wrong.append(f"{phrase!r} is a known misreading of {target}")
        elif phrase.lower() not in map(str.lower, about.get("names", [])):
            unclear.append(f"{phrase!r} is not among the stated names of {target}")
    return wrong, unclear


def compare_numbers(claim, computed):
    """Compare the stated numbers with the computed ones, within the tolerance of the claim."""
    tolerance = claim["tolerance"]
    rows, wrong, unknown = [], [], []
    for key, stated in claim["result"].items():
        limits = next((t for pattern, t in tolerance.items()
                       if isinstance(t, dict) and fnmatch(key, pattern)), tolerance)
        if key not in computed:
            unknown.append(f"the result contains {key}, which the claim does not compute")
            continue
        allowed = limits.get("absolute", 0) + limits.get("relative", 0) * abs(stated)
        agrees = bool(abs(computed[key] - stated) <= allowed)
        rows.append({"number": key, "stated": stated, "computed": computed[key], "agrees": agrees})
        if not agrees:
            wrong.append(f"{key} is {stated:g} in the figure, but {computed[key]:.4g} from the data")
    return rows, wrong, unknown


def _contains(text, phrase):
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE) is not None


def _words_without_label(text, labels):
    """The words of a text that no label covers, so that a reader can see what was not traced."""
    for phrase in sorted(labels, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", text, flags=re.IGNORECASE)
    words = re.findall(r"\w[\w-]*", text)
    return list(dict.fromkeys(w for w in words if re.search(r"[^\W\d]", w) and w.lower() not in SMALL_WORDS))


def _show(value):
    if isinstance(value, dict):
        value = value.get("value", value.get("any_of"))
    return value if isinstance(value, str) else str(value)
