"""The core operations (SPEC K1), each with the rules for when it is allowed (K3).

An operation gets the data of one recording and returns new data. It must not know the result.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import butter, ellip, ellipord, sosfilt, sosfiltfilt

from .meanings import Contradiction, Missing, Unknown


@dataclass
class Data:
    """Values of one recording with named axes, and what is known about them."""

    values: np.ndarray
    axes: list
    labels: dict
    unit: str
    zero_level: float | None
    history: list = field(default_factory=list)
    start_s: float = 0.0  # time of the first sample
    skip_missing: bool = False  # whether the claim says that missing values are left out of averages

    def axis(self, name):
        if name not in self.axes:
            raise Unknown(f"the data have no axis {name!r} at this step (they have {', '.join(self.axes) or 'none'})")
        return self.axes.index(name)


class Context:
    """What an operation may ask for besides the data."""

    def __init__(self, meanings, read):
        self.meanings, self.read = meanings, read

    @property
    def rate(self):
        return float(self.meanings.get("axes", "time", "rate_hz"))


def _complete(data, operation):
    if np.isnan(data.values).any():
        raise Unknown(f"{operation} is not defined for data with missing values")


def _continuous(data, operation):
    if "while" in data.history:
        raise Contradiction(f"{operation} needs continuous time, but parts of the recording were left out before")


def _mean(values, data, function=np.mean, **options):
    """Average that leaves out missing values, if the claim says so."""
    if not np.isnan(values).any():
        return function(values, **options)
    if not data.skip_missing:
        raise Unknown("there are missing values, and the claim does not state how they are treated")
    if np.isnan(values).all(axis=options["axis"]).any():
        raise Contradiction("an average has no values at all, because all of them are missing")
    return {np.mean: np.nanmean, np.median: np.nanmedian}[function](values, **options)


def _nearest(x):
    """Nearest whole number. Halves are rounded up."""
    return int(np.floor(x + 0.5))


def _window(data, context, window_s):
    """Slice of samples from window_s[0] up to, but not including, window_s[1]."""
    rate, size = context.rate, data.values.shape[data.axis("time")]
    first, last = (_nearest((t - data.start_s) * rate) for t in window_s)
    if first < 0 or last > size or last <= first:
        raise Contradiction(f"the window {list(window_s)} s is not inside the data, which run from "
                            f"{data.start_s:g} to {data.start_s + size / rate:g} s at the stated {rate:g} samples/s")
    return slice(first, last)


def _cut(data, context, window_s):
    window, axis = _window(data, context, window_s), data.axis("time")
    _continuous(data, "a window in time")
    index = [slice(None)] * data.values.ndim
    index[axis] = window
    return replace(data, values=data.values[tuple(index)], start_s=data.start_s + window.start / context.rate)


def keep(data, context, time_s):
    """Keep the samples of a time window."""
    context.meanings.get("axes", "time", "zero")
    cut = _cut(data, context, time_s)
    return replace(cut, history=cut.history + ["keep"])


def during(data, context, state):
    """Keep the samples during a state (e.g., quiet rest). What the state is belongs to the meanings.

    A state is defined by a trace that shares the time axis: the samples at which its absolute value is at
    most `absolute_at_most`, without those closer than `margin_s` to a sample at which it is larger.
    """
    about, axis = ("states", state), data.axis("time")
    trace, unit = (context.meanings.get(*about, key) for key in ("trace", "unit"))
    limit, margin = (float(context.meanings.get(*about, key)) for key in ("absolute_at_most", "margin_s"))
    stated = context.meanings.get("variables", trace, "unit")
    if stated != unit:
        raise Contradiction(f"{state} is defined in {unit}, but the unit of {trace} is {stated}")
    if any(h in data.history for h in ("keep", "align", "while")):
        raise Unknown("while has to come before keep and align, and can be used once")
    values = np.asarray(context.read(trace)[0], float).ravel()
    if values.size != data.values.shape[axis]:
        raise Contradiction(f"{trace} has {values.size} samples, but the data have {data.values.shape[axis]}")
    outside = ~(np.abs(values) <= limit)  # missing values are outside, too
    reach = _nearest(margin * context.rate)
    if reach:
        outside = np.convolve(outside, np.ones(2 * reach + 1), mode="same") > 0.5
    if outside.all():
        raise Contradiction(f"there is no {state} in a recording")
    return replace(data, values=np.compress(~outside, data.values, axis=axis), history=data.history + ["while"])


def band_pass(data, context, band_hz, order=None, zero_phase=True, mirror_s=0, design="butterworth",
              stop_hz=None, ripple_db=None, attenuation_db=None):
    """Butterworth filter (of order 4 by default) or elliptic filter, as second-order sections.

    The elliptic filter has the lowest order that keeps the band within ripple_db and lowers everything
    beyond stop_hz by attenuation_db. zero_phase filters forward and backward, so both effects double.
    mirror_s adds this many seconds, mirrored, at both ends before filtering, and removes them afterwards.
    """
    _complete(data, "filter")
    _continuous(data, "a filter")
    axis, rate = data.axis("time"), context.rate
    low, high = band_hz
    if low is not None and high is not None:
        kind, edge = "bandpass", [low, high]
    elif low is not None:
        kind, edge = "highpass", low
    else:
        kind, edge = "lowpass", high
    if np.max(edge) >= rate / 2:
        raise Contradiction(f"a filter up to {np.max(edge):g} Hz needs more than the stated {rate:g} samples/s")
    elliptic = (stop_hz, ripple_db, attenuation_db)
    if design == "butterworth" and elliptic == (None, None, None):
        sos = butter(order or 4, edge, btype=kind, fs=rate, output="sos")
    elif design == "elliptic" and order is None and None not in elliptic:
        lowest, natural = ellipord(edge, stop_hz, ripple_db, attenuation_db, fs=rate)
        sos = ellip(lowest, ripple_db, attenuation_db, natural, btype=kind, fs=rate, output="sos")
    else:
        raise Unknown("a filter is either butterworth, with an order, or elliptic, with stop_hz, ripple_db, "
                      "and attenuation_db")
    x = np.moveaxis(data.values, axis, -1)
    pad = min(_nearest(mirror_s * rate), x.shape[-1] - 1)
    if pad:
        x = np.concatenate([x[..., pad:0:-1], x, x[..., -2:-pad - 2:-1]], axis=-1)
    y = (sosfiltfilt if zero_phase else sosfilt)(sos, x, axis=-1)
    y = y[..., pad:y.shape[-1] - pad] if pad else y
    return replace(data, values=np.moveaxis(y, -1, axis), history=data.history + ["filter"],
                   zero_level=0.0 if low else data.zero_level)


def align(data, context, to, window_s):
    """Cut a window around every event. Adds the axis "trial"; time 0 becomes the event."""
    _continuous(data, "align")
    axis, rate = data.axis("time"), context.rate
    if context.meanings.get("variables", to, "unit") != "s":
        raise Contradiction(f"the times of {to} are not stated in seconds")
    if context.meanings.get("variables", to, "measures") != "event times":
        raise Contradiction(f"{to} is not stated to be event times")
    times, labels = context.read(to)
    x = np.moveaxis(data.values, axis, -1)
    before, after = (_nearest(t * rate) for t in window_s)
    trials, names = [], []
    event_axis = context.meanings.plain("variables", to, "axes")[0]
    for time, name in zip(np.asarray(times, float), labels[event_axis]):
        center = _nearest((time - data.start_s) * rate)
        if center + before < 0 or center + after > x.shape[-1]:
            raise Contradiction(f"the window around event {name} of {to} is not inside the recording")
        trials.append(x[..., center + before:center + after])
        names.append(name)
    if not trials:
        raise Contradiction(f"there are no events in {to}")
    axes = [a for a in data.axes if a != "time"]
    return replace(data, values=np.stack(trials), axes=["trial", *axes, "time"],
                   labels={**data.labels, "trial": names}, start_s=before / rate,
                   history=data.history + ["align"])


def _baseline(data, context, window_s):
    x = _cut(data, context, window_s).values if window_s else data.values
    return _mean(x, data, axis=data.axis("time"), keepdims=True)


def subtract_baseline(data, context, window_s=None):
    """Subtract the mean over time, or over a window in time."""
    return replace(data, values=data.values - _baseline(data, context, window_s), zero_level=0.0,
                   history=data.history + ["subtract baseline"])


def divide_by_baseline(data, context, window_s=None, again=False):
    """Divide by the mean over time, or over a window in time."""
    if any(str(h).startswith("divide") for h in data.history) and not again:
        raise Contradiction("the values are already divided by a baseline (set 'again: true' if this is meant)")
    if data.zero_level is None:
        raise Missing("zero_level, which is needed to divide by a baseline")
    if data.zero_level != 0 or "subtract baseline" in data.history:
        raise Contradiction("dividing by a baseline needs values that are proportional to the signal")
    return replace(data, values=data.values / _baseline(data, context, window_s), zero_level=1.0, unit="1",
                   history=data.history + ["divide by baseline"])


def _average(function):
    def average(data, context, over, window_s=None):
        if window_s is not None:
            data = _cut(data, context, window_s)
        for name in [over] if isinstance(over, str) else over:
            data = replace(data, values=_mean(data.values, data, function, axis=data.axis(name)),
                           axes=[a for a in data.axes if a != name],
                           labels={k: v for k, v in data.labels.items() if k != name})
        return data
    return average


def variance(data, context, over="time"):
    """Variance along one axis (divided by n - 1)."""
    _complete(data, "variance")
    axis = data.axis(over)
    if data.values.shape[axis] < 2:
        raise Contradiction(f"the variance over {over} needs at least two values")
    unit = data.unit if data.unit == "1" else f"({data.unit})^2"
    return replace(data, values=data.values.var(axis=axis, ddof=1), axes=[a for a in data.axes if a != over],
                   labels={k: v for k, v in data.labels.items() if k != over}, unit=unit, zero_level=0.0,
                   history=data.history + ["variance"])


def correlate(data, context, between, over="time", across=None):
    """Pearson correlation for every pair along one axis. Adds the axis "pair".

    across, e.g. {domain: [A, B]}, keeps the pairs with one member in A and the other in B.
    """
    if between == over or set(data.axes) != {between, over}:
        raise Unknown(f"correlate needs data with the axes {between} and {over} only, not {data.axes}")
    _complete(data, "correlate")
    x = data.values if data.axis(between) == 0 else data.values.T
    if len(x) < 2:
        raise Contradiction(f"there is only one {between}, so there are no pairs")
    x = x - x.mean(axis=1, keepdims=True)
    size = np.sqrt((x**2).sum(axis=1, keepdims=True))
    if np.any(size == 0):
        raise Contradiction(f"a {between} does not vary over {over}, so its correlation is not defined")
    x = x / size
    first, second = np.triu_indices(len(x), 1)
    names = data.labels[between]
    if across:
        (prop, sides), = across.items()
        if len(sides) != 2 or sides[0] == sides[1]:
            raise Unknown("across needs one property with two different values")
        context.meanings.get("axes", between, "members_meaning")
        if not any(context.meanings.plain("axes", between, "members", name, prop) for name in names):
            raise Missing(f"{prop} of the {between}s (axes.{between}.members.*.{prop})")
        found = np.array([str(context.meanings.plain("axes", between, "members", name, prop)) for name in names])
        a, b = (found == str(side) for side in sides)
        wanted = (a[first] & b[second]) | (b[first] & a[second])
        if not wanted.any():
            raise Contradiction(f"there are no pairs of {between}s with {prop} {sides[0]} and {sides[1]}")
        first, second = first[wanted], second[wanted]
    return Data((x @ x.T)[first, second], ["pair"], {"pair": _Pairs(names, first, second)}, "1", 0.0,
                data.history + ["correlate"])


class _Pairs:
    """Names of pairs, made only when asked for (there can be hundreds of thousands)."""

    def __init__(self, names, first, second):
        self.names, self.first, self.second = names, first, second

    def __len__(self):
        return len(self.first)

    def __getitem__(self, i):
        return f"{self.names[self.first[i]]}|{self.names[self.second[i]]}"


def fisher_z(data, context):
    """Inverse hyperbolic tangent of a correlation."""
    if "correlate" not in data.history:
        raise Contradiction("fisher_z is defined for correlations only")
    return replace(data, values=np.arctanh(data.values), history=data.history + ["fisher_z"])


OPERATIONS = {
    "keep": keep,
    "while": during,
    "filter": band_pass,
    "align": align,
    "subtract_baseline": subtract_baseline,
    "divide_by_baseline": divide_by_baseline,
    "mean": _average(np.mean),
    "median": _average(np.median),
    "variance": variance,
    "correlate": correlate,
    "fisher_z": fisher_z,
}

# meanings that an operation cannot do without, to name all missing ones at once
NEEDS = {
    "keep": [("axes", "time", "rate_hz"), ("axes", "time", "zero")],
    "while": [("axes", "time", "rate_hz")],
    "filter": [("axes", "time", "rate_hz")],
    "align": [("axes", "time", "rate_hz")],
}
