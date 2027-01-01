"""The definitions are compared with numpy and scipy, which compute the same in another way."""

import numpy as np
import pytest
import yaml
from scipy import signal, stats

from tracecheck import core
from tracecheck.fingerprint import value_digest
from tracecheck.library import Context, Definition, Library, as_data
from tracecheck.meanings import Contradiction, Meanings, Missing, Unknown

RATE = 100.0
TIME = np.arange(6000) / RATE
LIBRARY = Library()


def meaning(value):
    return {"value": value, "source": "test"}


def context(running=None, at_most=0.5, margin_s=0.1, unit="cm/s", events=None):
    description = {
        "axes": {"time": {"rate_hz": meaning(RATE), "zero": meaning("start")},
                 "cell": {"members_meaning": meaning("side"), "members": {f"c{i}": {"side": "left" if i < 2 else "right"}
                                                                           for i in range(5)}}},
        "variables": {"x": {"axes": ["cell", "time"], "unit": meaning("1")},
                      "running": {"axes": ["time"], "unit": meaning("cm/s")},
                      "sound": {"axes": ["event"], "unit": meaning("s"), "measures": meaning("event times")}},
        "states": {"rest": {"trace": meaning("running"), "unit": meaning(unit),
                            "absolute_at_most": meaning(at_most), "margin_s": meaning(margin_s),
                            "above": meaning(at_most)}}}
    values = {"running": (running, {}), "sound": (events, {"event": ["a", "b"]})}
    return Context(Meanings(description), values.get)


CONTEXT = context()


def data(values, **more):
    values = np.atleast_2d(np.asarray(values, float))
    return as_data(CONTEXT.meanings, "x", values, {"cell": [f"c{i}" for i in range(len(values))]},
                   **{"zero_level": 0.0, **more})


def apply(name, x, about=CONTEXT, **options):
    return LIBRARY.apply(name, about, x, **options)


def test_every_example_of_every_definition():
    assert LIBRARY.test() == []


def _walk(seed=0):
    return 3 + np.cumsum(np.random.default_rng(seed).normal(size=(3, 6000)), axis=1) / 10


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("band, kind", [([0.2, 2], "bandpass"), ([None, 2], "lowpass"), ([1, None], "highpass")])
def test_butterworth_filter_agrees_with_scipy(order, band, kind):
    x, edge = _walk(), [f for f in band if f]
    sos = signal.butter(order, edge if len(edge) == 2 else edge[0], kind, fs=RATE, output="sos")
    y = apply("filter", data(x), band_hz=band, order=order)
    assert y.values == pytest.approx(signal.sosfiltfilt(sos, x), abs=1e-8)
    y = apply("filter", data(x), band_hz=band, order=order, zero_phase=False)
    assert y.values == pytest.approx(signal.sosfilt(sos, x), abs=1e-8)


@pytest.mark.parametrize("band, stop, kind", [([2, 8], [1.7, 14.3], "bandpass"), ([0.5, 8], [0.2, 14], "bandpass"),
                                              ([None, 8], [None, 10], "lowpass"), ([3, None], [2, None], "highpass")])
@pytest.mark.parametrize("ripple, attenuation", [(0.1, 60), (1, 30)])
def test_elliptic_filter_agrees_with_scipy(band, stop, kind, ripple, attenuation):
    x, (edge, beyond) = _walk(), ([f for f in e if f] for e in (band, stop))
    if len(edge) == 1:
        edge, beyond = edge[0], beyond[0]
    order, natural = signal.ellipord(edge, beyond, ripple, attenuation, fs=RATE)
    sos = signal.ellip(order, ripple, attenuation, natural, kind, fs=RATE, output="sos")
    y = apply("filter", data(x), design="elliptic", band_hz=band, stop_hz=stop, ripple_db=ripple,
              attenuation_db=attenuation)
    assert y.values == pytest.approx(signal.sosfiltfilt(sos, x), abs=1e-8)


@pytest.mark.parametrize("repeat, mode", [(False, "reflect"), (True, "symmetric")])
def test_mirrored_ends(repeat, mode):
    x, pad = _walk(), 500
    sos = signal.butter(4, [0.3, 3], "bandpass", fs=RATE, output="sos")
    longer = np.pad(x, ((0, 0), (pad, pad)), mode=mode)
    y = apply("filter", data(x), band_hz=[0.3, 3], mirror_s=5, mirror_repeats_ends=repeat)
    assert y.values == pytest.approx(signal.sosfiltfilt(sos, longer)[:, pad:-pad], abs=1e-8)
    assert y.zero_level == 0 and y.about["time"].start == 0


@pytest.mark.parametrize("options, error", [
    ({"band_hz": [1, 60]}, Contradiction), ({"band_hz": [2, 8], "stop_hz": [1, 9]}, Unknown),
    ({"band_hz": [2, 8], "design": "elliptic"}, Unknown), ({"band_hz": [2, 8], "colour": 1}, Unknown)])
def test_wrong_filters_are_refused(options, error):
    with pytest.raises(error):
        apply("filter", data(TIME), **options)


def test_correlate():
    x = np.random.default_rng(1).normal(size=(5, 400))
    y = apply("correlate", data(x), between="cell")
    assert y.values == pytest.approx(np.corrcoef(x)[np.triu_indices(5, 1)])
    assert len(y.labels["pair"]) == 10 and y.labels["pair"][0] == "c0|c1"


def test_keep_and_window():
    y = apply("keep", data(TIME), time_s=[10, 20])
    assert y.values[0, 0] == 10 and y.values.shape == (1, 1000) and y.about["time"].start == 10
    assert apply("mean", y, over="time", window_s=[10, 11]).values[0] == pytest.approx(10.495)
    with pytest.raises(Contradiction):
        apply("keep", data(TIME), time_s=[0, 61])


def test_normalizing_twice_is_refused():
    once = apply("divide_by_baseline", data(TIME + 1))
    assert once.values.mean() == pytest.approx(1) and once.zero_level == 1
    with pytest.raises(Contradiction):
        apply("divide_by_baseline", once)
    with pytest.raises(Contradiction):
        apply("divide_by_baseline", data(TIME, zero_level=1.0))


def test_fingerprint_depends_on_values_only():
    x = np.array([[1.5, -0.0, np.nan], [2, 3, 4]], dtype=np.float32)
    same = np.asfortranarray(x.astype(">f8"))
    same[0, 1] = 0.0
    assert value_digest(x) == value_digest(same)
    assert value_digest(x) != value_digest(x.T)
    # fixed for all time: a change of this number changes every fingerprint ever recorded
    assert value_digest([[1, 2], [3, 4]]) == "ddba208af875d2d4bd83ae71eab295d4cfdeafc640f0b7fbfefcd8b428b9a819"
    assert value_digest(["a", "ä"]) == value_digest(np.array(["a", "ä"], dtype=object))


def test_while_keeps_a_state_with_its_margin():
    running = np.zeros(TIME.size)
    running[1000:1100], running[3000] = -5, np.nan
    y = apply("while", data(TIME), context(running), state="rest")
    kept = np.setdiff1d(np.arange(TIME.size), np.r_[990:1110, 2990:3011])
    assert y.values[0] == pytest.approx(TIME[kept])
    assert apply("variance", y).values[0] == pytest.approx(np.var(TIME[kept], ddof=1))
    for name, options in (("filter", {"band_hz": [1, 3]}), ("keep", {"time_s": [0, 1]})):
        with pytest.raises(Contradiction):  # time is no longer continuous
            apply(name, y, **options)
    y = apply("while", data(TIME), context(running), state="rest", ends=True)
    assert y.values[0] == pytest.approx(TIME[kept][10:-10])
    y = apply("while", apply("keep", data(TIME), time_s=[1, None]), context(running), state="rest")
    assert y.values[0] == pytest.approx(TIME[kept][100:])
    for wrong in (context(running, unit="m/s"), context(running + 9), context(running[1:])):
        with pytest.raises(Contradiction):
            apply("while", data(TIME), wrong, state="rest")
    with pytest.raises(Contradiction):  # the trace starts at another time
        apply("while", apply("keep", data(TIME), time_s=[1, 60]), context(running[100:]), state="rest")


def test_align():
    x = np.random.default_rng(2).normal(size=(2, 6000))
    y = apply("align", data(x), context(events=[10.004, 20.0]), to="sound", window_s=[-0.5, 1])
    assert y.axes == ["cell", "trial", "time"] and y.labels["trial"] == ["a", "b"]
    assert np.array_equal(y.values, np.stack([x[:, 950:1100], x[:, 1950:2100]], axis=1))
    assert apply("mean", y, over="time", window_s=[0, 0.1]).values[0, 0] == pytest.approx(x[0, 1000:1010].mean())
    with pytest.raises(Contradiction):
        apply("align", data(x), context(events=[0.2, 20.0]), to="sound", window_s=[-0.5, 1])


def test_align_to_the_start_of_a_state():
    x, trace = np.random.default_rng(2).normal(size=(2, 6000)), np.zeros(6000)
    for first, last in ((0, 30), (40, 60), (950, 1000), (2000, 2300), (5950, 6000)):
        trace[first:last] = 1 + first / 1000  # different levels are the same state
    about = context(trace)
    y = apply("align_to_start", data(x), about, state="rest", window_s=[-0.5, 1], complete=True)
    assert y.axes == ["cell", "trial", "time"] and y.about["time"].start == -0.5
    assert np.array_equal(y.values, np.stack([x[:, 900:1050], x[:, 1950:2100]], axis=1))
    later = apply("keep", data(x), about, time_s=[20.5, 60])  # begins in the state
    with pytest.raises(Contradiction):
        apply("align_to_start", later, about, state="rest", window_s=[-0.5, 1], complete=True)
    later = apply("keep", data(x), about, time_s=[19.5, 60])
    assert np.array_equal(apply("align_to_start", later, about, state="rest", window_s=[-0.5, 1], complete=True).values,
                          x[:, None, 1950:2100])
    with pytest.raises(Contradiction):  # the windows of two starts are not inside the recording
        apply("align_to_start", data(x), about, state="rest", window_s=[-0.5, 1])


def test_correlate_across_two_parts():
    x = np.random.default_rng(1).normal(size=(5, 400))
    y = apply("correlate", data(x), between="cell", across={"side": ["left", "right"]})
    assert y.values == pytest.approx(np.corrcoef(x)[:2, 2:].ravel())
    assert apply("fisher_z", y).values == pytest.approx(np.arctanh(y.values))
    with pytest.raises(Contradiction):
        apply("correlate", data(x), between="cell", across={"side": ["left", "middle"]})
    with pytest.raises(Missing):  # nothing states which cells belong to which layer
        apply("correlate", data(x), between="cell", across={"layer": ["2", "5"]})


def test_missing_values_need_a_statement():
    x = np.random.default_rng(1).normal(size=(4, 50))
    x[1, 3:9] = x[2, 0] = np.nan
    for name, function in (("mean", np.nanmean), ("median", np.nanmedian)):
        assert apply(name, data(x, skip_missing=True), over="time").values == pytest.approx(function(x, axis=1))
        with pytest.raises(Unknown):
            apply(name, data(x), over="time")
    assert apply("variance", data(x, skip_missing=True)).values == pytest.approx(np.nanvar(x, axis=1, ddof=1))


# ---- basic steps ----------------------------------------------------------------------------

def quantity(values, unit, axes=("cell",), labels=None):
    values = np.asarray(values, float)
    about = {n: core.Axis(size, labels) for n, size in zip(axes, values.shape)}
    return core.Data(values, list(axes), about, core.unit(unit))


def test_units():
    way, time = quantity([6.0], "cm"), quantity([2.0], "s")
    speed = core.arithmetic("divide", way, time)
    assert speed.unit == core.unit("cm/s") and core.unit("Hz") == core.unit("1/s")
    assert core.arithmetic("less", speed, 0).values.tolist() == [False]
    for wrong in (time, quantity([1.0], "m/s"), 5):
        with pytest.raises(Contradiction):
            core.arithmetic("add", speed, wrong)
    with pytest.raises(Contradiction):
        core.STEPS["exp"](speed)


def test_values_are_joined_by_their_labels():
    """For example, two tables about genes that are sorted in different ways."""
    a, b = quantity([1, 2, 3], "1", ["gene"], ["x", "y", "z"]), quantity([10, 20, 30], "1", ["gene"], ["z", "x", "y"])
    with pytest.raises(Contradiction):
        core.arithmetic("multiply", a, b)
    with pytest.raises(Contradiction):
        core.total_of_product(a, b, "gene")
    assert core.arithmetic("multiply", a, core.match(b, "gene", a)).values.tolist() == [20, 60, 30]
    with pytest.raises(Missing):
        core.match(quantity([1, 2], "1", ["gene"], ["x", "y"]), "gene", a)


def test_total_of_product_is_the_total_of_the_product():
    random = np.random.default_rng(0)
    a, b = quantity(random.normal(size=(3, 7)), "cm", ["cell", "time"]), quantity(random.normal(size=(7, 3)), "s",
                                                                                 ["time", "cell"])
    for one, other in ((a, b), (a, core.rename(b, "cell", "other")), (a, a)):
        slow = core.total(core.arithmetic("multiply", one, other), "time")
        fast = core.total_of_product(one, other, "time")
        assert fast.axes == slow.axes and fast.unit == slow.unit and fast.values == pytest.approx(slow.values)


def test_ranks_and_random_order():
    x = quantity([5, 1, 3], "cm")
    place = core.positions(0, 3, "cell")
    order = core.sort(core.replace(place, about=x.about), "cell", x)
    assert order.values.tolist() == [1, 2, 0]
    a, b = (core.sort(core.positions(0, 50, "cell"), "cell", core.random("cell", 50, 3)).values for _ in range(2))
    assert np.array_equal(a, b) and not np.array_equal(a, np.arange(50)) and set(a) == set(range(50))


def test_regression_agrees_with_least_squares():
    """One value per gene and cell type, with two properties of the genes as further variables."""
    random = np.random.default_rng(5)
    a, b, y = random.normal(size=(3, 200))
    x = random.normal(size=(200, 4)) + a[:, None]
    found = LIBRARY.apply("slope", None, quantity(y, "1", ["gene"]), quantity(x, "1", ["gene", "type"]), "gene",
                          [quantity(a, "cm", ["gene"]), quantity(b + a, "1", ["gene"])])
    expected = [np.linalg.lstsq(np.c_[x[:, i], a, b + a, np.ones(200)], y, rcond=None)[0][0] for i in range(4)]
    assert found.axes == ["type"] and found.values == pytest.approx(expected)


# ---- the language of definitions --------------------------------------------------------------

def _library(tmp_path, formula, name="mine"):
    about = {"version": 1, "says": "a test", "tested_in": "here", "formula": formula}
    (tmp_path / "lab.yaml").write_text(yaml.safe_dump({name: about}))
    return Library(tmp_path)


def test_a_lab_can_add_a_definition(tmp_path):
    library = _library(tmp_path, "def mine(x):\n    return mean(x, 'time') * 2")
    assert library.apply("mine", CONTEXT, data(TIME)).values[0] == pytest.approx(2 * TIME.mean())
    assert library.uses("mine") == {"mine", "mean", "window", "nearest"}
    assert library.definitions["mine"].state()["confirmed_by"] is None


@pytest.mark.parametrize("formula", [
    "def mine(x):\n    import os", "def mine(x):\n    return x.values", "def mine(x):\n    return open('file')",
    "def mine(x):\n    return mine(x)", "def mine(x):\n    while x > 0:\n        x = 1", "def mine(x):\n    return lambda: x",
    "def other(x):\n    return x", "def mine(x):\n    return [y for y in x]", "def mine(x):\n    return (x.a)(1)"])
def test_what_a_definition_cannot_do(tmp_path, formula):
    with pytest.raises(ValueError):
        _library(tmp_path, formula)


def test_no_definition_replaces_another(tmp_path):
    with pytest.raises(ValueError):
        _library(tmp_path, "def mean(x):\n    return x", "mean")


def test_a_definition_states_what_it_is():
    with pytest.raises(ValueError):
        Definition("f", {"version": 1, "formula": "def f(x):\n    return x"})
