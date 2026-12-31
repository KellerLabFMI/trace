import numpy as np
import pytest
from scipy import stats

from tracecheck.fingerprint import value_digest
from tracecheck.meanings import Contradiction, Missing, Meanings, Unknown
from tracecheck.operations import OPERATIONS, Context, Data
from tracecheck.statistics import summarize

RATE = 100.0
CONTEXT = Context(Meanings({"axes": {"time": {"rate_hz": {"value": RATE, "source": "test"},
                                              "zero": {"value": "start", "source": "test"}}}}), None)
TIME = np.arange(6000) / RATE


def data(values, zero_level=0.0, history=()):
    return Data(np.atleast_2d(np.asarray(values, float)), ["cell", "time"],
                {"cell": [f"c{i}" for i in range(len(np.atleast_2d(values)))]}, "1", zero_level, list(history))


def apply(name, x, **options):
    return OPERATIONS[name](x, CONTEXT, **options)


@pytest.mark.parametrize("mirror_s", [0, 5])
def test_filter_keeps_its_band_and_the_phase(mirror_s):
    slow, inside, fast = (np.sin(2 * np.pi * f * TIME) for f in (0.02, 1.0, 20.0))
    y = apply("filter", data(slow + inside + fast), band_hz=[0.3, 3], mirror_s=mirror_s).values[0]
    assert y.shape == TIME.shape
    assert np.abs(y - inside)[1000:-1000].max() < 0.02


def test_filter_above_half_the_rate_is_refused():
    with pytest.raises(Contradiction):
        apply("filter", data(TIME), band_hz=[1, 60])


def test_correlate():
    x = np.random.default_rng(1).normal(size=(5, 400))
    y = apply("correlate", data(x), between="cell")
    assert y.values == pytest.approx(np.corrcoef(x)[np.triu_indices(5, 1)])
    assert len(y.labels["pair"]) == 10 and y.labels["pair"][0] == "c0|c1"


def test_keep_and_window():
    y = apply("keep", data(TIME), time_s=[10, 20])
    assert y.values[0, 0] == 10 and y.values.shape == (1, 1000) and y.start_s == 10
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


def test_statistics():
    a, b = {"x": 1.0, "y": 2.0, "z": 4.0}, {"z": 6.0, "x": 2.5, "y": 2.2}
    out = summarize({"a": a, "b": b}, "paired t")
    assert out["change.z"] == 2 and out["change"] == pytest.approx((1.5 + 0.2 + 2) / 3)
    assert out["p"] == pytest.approx(stats.ttest_rel([2.5, 2.2, 6], [1, 2, 4]).pvalue)
    assert out["sem.a"] == pytest.approx(stats.sem([1, 2, 4]))


def test_fingerprint_depends_on_values_only():
    x = np.array([[1.5, -0.0, np.nan], [2, 3, 4]], dtype=np.float32)
    same = np.asfortranarray(x.astype(">f8"))
    same[0, 1] = 0.0
    assert value_digest(x) == value_digest(same)
    assert value_digest(x) != value_digest(x.T)
    # fixed for all time: a change of this number changes every fingerprint ever recorded
    assert value_digest([[1, 2], [3, 4]]) == "ddba208af875d2d4bd83ae71eab295d4cfdeafc640f0b7fbfefcd8b428b9a819"
    assert value_digest(["a", "ä"]) == value_digest(np.array(["a", "ä"], dtype=object))


def _resting(running, at_most=0.5, margin_s=0.1, unit="cm/s"):
    def meaning(value):
        return {"value": value, "source": "test"}
    description = {
        "axes": {"time": {"rate_hz": meaning(RATE), "zero": meaning("start")},
                 "cell": {"members_meaning": meaning("side"), "members": {f"c{i}": {"side": "left" if i < 2 else "right"}
                                                                           for i in range(5)}}},
        "variables": {"running": {"axes": ["time"], "unit": meaning("cm/s")}},
        "states": {"rest": {"trace": meaning("running"), "unit": meaning(unit),
                            "absolute_at_most": meaning(at_most), "margin_s": meaning(margin_s)}}}
    return Context(Meanings(description), lambda name: (running, {}))


def test_while_keeps_a_state_with_its_margin():
    running = np.zeros(TIME.size)
    running[1000:1100], running[3000] = -5, np.nan
    y = OPERATIONS["while"](data(TIME), _resting(running), state="rest")
    kept = np.setdiff1d(np.arange(TIME.size), np.r_[990:1110, 2990:3011])
    assert y.values[0] == pytest.approx(TIME[kept])
    assert OPERATIONS["variance"](y, CONTEXT).values[0] == pytest.approx(np.var(TIME[kept], ddof=1))
    for name, options in (("filter", {"band_hz": [1, 3]}), ("keep", {"time_s": [0, 1]})):
        with pytest.raises(Contradiction):  # time is no longer continuous
            apply(name, y, **options)
    with pytest.raises(Contradiction):
        OPERATIONS["while"](data(TIME), _resting(running, unit="m/s"), state="rest")
    with pytest.raises(Contradiction):
        OPERATIONS["while"](data(TIME), _resting(running + 9), state="rest")
    with pytest.raises(Unknown):
        OPERATIONS["while"](apply("keep", data(TIME), time_s=[1, 60]), _resting(running[100:]), state="rest")


def test_elliptic_filter():
    options = {"design": "elliptic", "band_hz": [2, 8], "stop_hz": [1.7, 14.3], "ripple_db": 0.1, "attenuation_db": 60}
    slow, inside, fast = (np.sin(2 * np.pi * f * TIME) for f in (1.5, 5.0, 20.0))
    y = apply("filter", data(slow + inside + fast), **options).values[0]
    assert np.abs(y - inside)[1500:-1500].max() < 0.03
    for wrong in ({"order": 4}, {"stop_hz": None}, {"design": "butterworth"}):
        with pytest.raises(Unknown):
            apply("filter", data(slow), **{**options, **wrong})


def test_correlate_across_two_parts():
    x = np.random.default_rng(1).normal(size=(5, 400))
    y = OPERATIONS["correlate"](data(x), _resting(None), between="cell", across={"side": ["left", "right"]})
    assert y.values == pytest.approx(np.corrcoef(x)[:2, 2:].ravel())
    with pytest.raises(Contradiction):
        OPERATIONS["correlate"](data(x), _resting(None), between="cell", across={"side": ["left", "middle"]})
    with pytest.raises(Missing):  # nothing states which cells belong to which layer
        OPERATIONS["correlate"](data(x), _resting(None), between="cell", across={"layer": ["2", "5"]})
