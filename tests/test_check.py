import json

import numpy as np
import pytest
from scipy import stats

from examples.made_up import RATE, MadeUp
from tests.known_errors import ERRORS, _set, run
from tracecheck import cli, test_loader


def test_example_agrees_with_an_independent_computation():
    report, loader = run(), MadeUp()
    assert report["answer"] == "consistent", report["reasons"]
    response = {"control": [], "drug": []}
    for name, data in loader.data.items():
        windows = [int(round(t * RATE)) for t in data["stimulus"]]
        one = [data["activity"][:, w:w + 20].mean() - data["activity"][:, w - 20:w].mean() for w in windows]
        response[loader.about[name]["condition"]].append(np.mean(one))
    assert report["computed"]["mean.control"] == pytest.approx(np.mean(response["control"]), abs=1e-12)
    assert report["computed"]["p"] == pytest.approx(stats.ttest_rel(response["drug"], response["control"]).pvalue)
    assert [d["property"] for d in report["differences"]] == ["order", "route"]
    assert set(report["recordings"]) == set(loader.data)


@pytest.mark.parametrize("name", ERRORS)
def test_known_errors_are_found(name):
    arguments, silent = ERRORS[name]
    report = run(**arguments)
    assert report["answer"] == ("cannot tell" if name == "only half of the cells used" else "inconsistent")
    if silent and report.get("comparison"):
        assert all(row["agrees"] for row in report["comparison"])


def _without(*path):
    def change(tree):
        for key in path[:-1]:
            tree = tree[key]
        del tree[path[-1]]
    return change


@pytest.mark.parametrize("path", [("axes", "time", "rate_hz"), ("variables", "activity", "unit"),
                                  ("design", "independent_unit")])
def test_a_missing_meaning_is_named(path):
    report = run(change_meanings=_without(*path))
    assert report["answer"] == "cannot tell"
    assert ".".join(path) in report["reasons"][0]


def test_all_missing_meanings_are_named_at_once():
    def change(description):
        del description["axes"]["time"]["rate_hz"], description["design"]["independent_unit"]
    reason, = run(change_meanings=change)["reasons"]
    assert "axes.time.rate_hz" in reason and "design.independent_unit" in reason


def test_a_meaning_without_a_source_is_missing():
    report = run(change_meanings=_without("variables", "activity", "unit", "source"))
    assert report["answer"] == "cannot tell" and "source" in report["reasons"][0]


def test_an_open_interpretation_is_not_settled_by_the_result():
    """Two possible conditions of a recording: one fits the figure, but the checker does not choose it."""
    either = {"any_of": ["control", "other"]}
    report = run(change_meanings=_set("observations", "rec-1-control", "condition", to=either))
    assert report["answer"] == "cannot tell"
    assert {r["answer"] for r in report["interpretations"]} == {"consistent", "inconsistent"}
    assert "observations.rec-1-control.condition" in report["reasons"][0]


def test_an_open_interpretation_that_the_figure_does_not_use_does_not_matter():
    report = run(change_meanings=_set("observations", "rec-1-control", "room", to={"any_of": ["A", "B"]}))
    assert report["answer"] == "consistent"


def test_unconfirmed_meanings_are_listed():
    report = run(change_meanings=_set("axes", "time", "rate_hz", "confirmed_by", to=None))
    assert report["answer"] == "consistent" and report["unconfirmed"] == ["axes.time.rate_hz"]


@pytest.mark.parametrize("change, reason", [
    (_set("steps", to=[{"magic": {}}]), "unknown definition: magic"),
    (_set("steps", 0, to={"align": {"to": "stimulus"}}), "window_s"),
    (_set("tolerance", to={}), "tolerance"),
    (_set("result", to={}), "no result"),
    (_set("steps", 3, to={"mean": {"over": "trial"}}), "still have the axes"),
    (_set("labels", "cells", to="axes.nothing"), "not stated"),
])
def test_an_incomplete_claim_gives_cannot_tell(change, reason):
    report = run(change_claim=change)
    assert report["answer"] == "cannot tell" and reason in " ".join(report["reasons"])


def test_picking_one_recording_per_animal():
    def claim(c):
        c["groups"]["control"] = {"route": ["none", "injected"], "condition": ["control"]}
        c["pick"] = {"control": {"last_by": "order", "before": "treated", "within": "animal"}}
    assert run(change_claim=claim)["answer"] == "consistent"


def test_loader_tests():
    assert test_loader(MadeUp()) == []

    class Bad(MadeUp):
        def read(self, variable, observation):
            values, labels = super().read(variable, observation)
            return values, {**labels, "cell": ["c0"] * 12}
    assert any("repeated labels" in p for p in test_loader(Bad()))


def test_command_line(tmp_path, capsys):
    out = tmp_path / "report.json"
    arguments = ["--loader", "examples.made_up:load"]
    assert cli.main(["examples/response.yaml", *arguments, "--report", str(out)]) == 0
    assert "CONSISTENT" in capsys.readouterr().out
    assert json.loads(out.read_text())["answer"] == "consistent"
    assert cli.main(arguments) == 0


def test_time_stamps_as_sample_numbers():
    def samples(description):
        description["variables"]["stamps"]["unit"]["value"] = "samples"

    def with_rate(rate):
        def change(description):
            samples(description)
            description["variables"]["stamps"]["samples_per_s"] = {"value": rate, "source": "test"}
        return change
    report = run(change_meanings=samples)
    assert report["answer"] == "cannot tell" and "variables.stamps.samples_per_s" in report["reasons"][0]
    assert run(change_meanings=with_rate(1000))["answer"] == "consistent"
    assert run(change_meanings=with_rate(10000))["answer"] == "inconsistent"


def test_time_stamps_that_go_backward_are_listed():
    def change(loader):
        loader.data["rec-4-drug"]["stamps"] = loader.data["rec-4-drug"]["stamps"].copy()
        loader.data["rec-4-drug"]["stamps"][50] = 0
    report = run(change_data=change)
    assert report["answer"] == "consistent"
    assert "the time stamps of rec-4-drug do not increase in 1 places" in report["remarks"]
    assert not any("time stamps" in remark for remark in run()["remarks"])


def test_words_are_found_without_a_list_of_misreadings():
    def without_misreadings(description):
        for part in ("variables", "conditions"):
            for about in description[part].values():
                about.pop("misreadings", None)

    def add(claim):
        claim["text"] = claim["text"].replace("all cells", "all somatosensory cells")
    report = run(change_claim=add, change_meanings=without_misreadings)
    assert report["answer"] == "consistent"
    remark, = [r for r in report["remarks"] if "without a label" in r]
    assert "somatosensory" in remark and "stimulus" not in remark

    def add_label(claim):
        add(claim)
        claim["labels"]["somatosensory"] = "axes.cell"
    report = run(change_claim=add_label, change_meanings=without_misreadings)
    assert report["answer"] == "cannot tell"
    assert "'somatosensory' is not among the stated names of axes.cell" in report["reasons"]


def test_a_rate_can_be_stated_for_every_recording():
    def change(description, without=()):
        description["variables"]["stamps"]["unit"]["value"] = "samples"
        description["variables"]["stamps"]["samples_per_s"] = {"property": "aux rate"}
        description["properties"]["aux rate"] = {"source": "test"}
        for name, about in description["observations"].items():
            if name not in without:
                about["aux rate"] = 1000
    assert run(change_meanings=change)["answer"] == "consistent"
    report = run(change_meanings=lambda d: change(d, without=["rec-4-drug"]))
    assert report["answer"] == "cannot tell" and "rec-4-drug.aux rate" in report["reasons"][0]


@pytest.mark.parametrize("samples, rate, answer", [(1200, None, "consistent"), (60000, None, "inconsistent"),
                                                   (60000, 1000, "consistent"), (60000, 500, "inconsistent")])
def test_traces_share_one_rate_unless_they_state_their_own(samples, rate, answer):
    def change(description):
        own = {"rate_hz": {"value": rate, "source": "test"}} if rate else None
        description["axes"]["time"]["shared_by"] = {"EEG": own}

    def add(loader):
        read = loader.read
        loader.read = lambda v, o: (np.zeros(samples), {}) if v == "EEG" else read(v, o)
    assert run(change_meanings=change, change_data=add)["answer"] == answer


def test_a_state_has_to_be_defined_and_named_in_the_text():
    """"At rest" is not something the values can tell: its definition is a meaning (D5)."""
    def only_at_rest(claim):
        claim["steps"] = [{"while": {"state": "rest"}}, {"variance": {"over": "time"}}, {"mean": {"over": "cell"}}]
        claim["text"] += " Only rest."
        claim["labels"]["rest"] = "states.rest"
        claim["result"], claim["states"] = {"n.treated": 6}, {}

    def define(description):
        about = {"trace": "running", "unit": "cm/s", "absolute_at_most": 1, "margin_s": 0}
        description["states"] = {"rest": {**{k: {"value": v, "source": "test"} for k, v in about.items()},
                                          "names": ["rest"]}}
        description["variables"]["running"] = {"axes": ["time"], "unit": {"value": "cm/s", "source": "test"}}

    def add_running(loader):
        read, has = loader.read, loader.has
        loader.has = lambda variable, o: variable == "running" or has(variable, o)
        loader.read = lambda variable, o: ((np.arange(int(60 * RATE)) % 3, {}) if variable == "running"
                                           else read(variable, o))

    report = run(only_at_rest)
    assert report["answer"] == "cannot tell" and "states.rest.absolute_at_most" in report["reasons"][0]
    report = run(only_at_rest, define, add_running)
    assert report["answer"] == "consistent", report["reasons"]
    assert "states.rest.margin_s" in report["unconfirmed"]

    def by_setup(without=()):
        def change(description):
            define(description)
            description["states"]["rest"]["absolute_at_most"] = {"property": "limit"}
            description["properties"]["limit"] = {"source": "test"}
            for name, about in description["observations"].items():
                if name not in without:
                    about["limit"] = 1
        return change
    assert run(only_at_rest, by_setup(), add_running)["computed"] == report["computed"]
    missing = run(only_at_rest, by_setup(["rec-4-drug"]), add_running)
    assert missing["answer"] == "cannot tell" and "rec-4-drug.limit" in missing["reasons"][0]

    def unnamed(claim):
        only_at_rest(claim)
        del claim["labels"]["rest"]
    report = run(unnamed, define, add_running)
    assert report["answer"] == "cannot tell" and "states.rest" in report["reasons"][0]


def test_recordings_can_be_joined_before_a_step():
    """The variance of joined recordings is not the mean of their variances."""
    def claim(steps):
        def change(c):
            c["groups"] = {"all": {"condition": ["control", "drug"]}}
            c["steps"], c["states"], c["compare"] = steps, {}, {"unit": "animal"}
            c["result"], c["tolerance"] = {"n.all": 6}, {"absolute": 0}
        return change

    loader = MadeUp()
    own = [loader.data[f"rec-1-{c}"]["activity"] for c in ("control", "drug")]
    last = [{"variance": {"over": "time"}}, {"mean": {"over": "cell"}}, {"mean": {"over": "recording"}}]
    for steps, expected in (
            (last, np.mean([x.var(axis=1, ddof=1).mean() for x in own])),
            ([{"join": {"over": "recording", "per": []}}, *last],
             np.concatenate(own, axis=1).var(axis=1, ddof=1).mean()),
            ([{"join": {"over": "recording", "per": ["condition"]}}, *last],
             np.mean([x.var(axis=1, ddof=1).mean() for x in own]))):
        report = run(change_claim=claim(steps))
        assert report["computed"]["value.all.animal-1"] == pytest.approx(expected), report["reasons"]
    report = run(change_claim=claim([{"join": {"over": "recording", "per": []}}, {"filter": {"band_hz": [1, 3]}}, *last]))
    assert report["answer"] == "inconsistent" and "continuous" in report["reasons"][0]
