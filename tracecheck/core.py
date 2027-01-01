"""The basic steps (SPEC K1), each with the rules for when it is allowed (K3).

Everything that a claim computes consists of these steps. Whatever has a name of its own (a mean, a filter, a
correlation) is a definition made from them, and is not part of the checker (K2, see library.py).
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import lfilter

from .meanings import Contradiction, Missing, Unknown


@dataclass
class Axis:
    """What is known about the positions along an axis. A regular axis has a start and a step."""

    size: int
    labels: object = None
    start: float = 0.0
    step: float | None = None
    unit: str = "1"

    def same(self, other):
        labels = self.labels is other.labels or None in (self.labels, other.labels) or (
            len(self.labels) == len(other.labels) and all(a == b for a, b in zip(self.labels, other.labels)))
        return self.size == other.size and labels and self.step == other.step and abs(self.start - other.start) < 1e-9


@dataclass
class Data:
    """Numbers with named axes, and what is known about them."""

    values: np.ndarray
    axes: list = field(default_factory=list)  # names, in the order of the array
    about: dict = field(default_factory=dict)  # name: Axis
    unit: dict = field(default_factory=dict)  # e.g. {"cm": 1, "s": -1}
    zero_level: float | None = None
    history: list = field(default_factory=list)
    skip_missing: bool = False  # whether the claim says that missing values are left out

    def axis(self, name):
        if name not in self.axes:
            raise Unknown(f"the data have no axis {name!r} at this step (they have {', '.join(self.axes) or 'none'})")
        return self.axes.index(name)

    @property
    def labels(self):
        return {name: self.about[name].labels for name in self.axes}


# ---- units --------------------------------------------------------------------------------

def unit(text):
    """The powers in a unit: cm/s is {cm: 1, s: -1}. Hz is 1/s."""
    powers = {}
    for i, part in enumerate(str(text).split("/")):
        for factor in part.strip("() ").split("*"):
            name, _, power = factor.strip().partition("^")
            if name and name != "1":
                name, sign = ("s", -1) if name == "Hz" else (name, 1)
                powers[name] = powers.get(name, 0) + sign * float(power or 1) * (-1 if i else 1)
    return {name: power for name, power in powers.items() if power}


def show_unit(powers):
    return "*".join(name if p == 1 else f"{name}^{p:g}" for name, p in sorted(powers.items())) or "1"


def _times(a, b, sign=1):
    return {n: p for n in {**a, **b} if (p := a.get(n, 0) + sign * b.get(n, 0))}


def _pure(x, step):
    if isinstance(x, Data) and x.unit:
        raise Contradiction(f"{step} needs numbers without a unit, but these are in {show_unit(x.unit)}")
    return x


# ---- arithmetic and comparison ------------------------------------------------------------

def _together(a, b):
    """Two arrays with the same axes. Values belong together only if their positions agree."""
    for name in set(a.axes) & set(b.axes):
        if not a.about[name].same(b.about[name]):
            raise Contradiction(f"the values along {name} do not belong together: their number, labels, or times differ")
    axes = a.axes + [n for n in b.axes if n not in a.axes]
    values = []
    for x in (a, b):
        order = [x.axes.index(n) for n in axes if n in x.axes]
        values.append(x.values.transpose(order).reshape([x.about[n].size if n in x.axes else 1 for n in axes]))
    return axes, {**b.about, **a.about}, values


ARITHMETIC = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply, "divide": np.divide,
              "less": np.less, "at most": np.less_equal, "greater": np.greater, "at least": np.greater_equal,
              "equal": np.equal, "not equal": np.not_equal, "and": np.logical_and, "or": np.logical_or}


def arithmetic(name, a, b, function=None):
    given = [x if isinstance(x, Data) else Data(np.asarray(x)) for x in (a, b)]
    x, y = given
    powers = {}
    if name in ("multiply", "divide"):
        powers = _times(x.unit, y.unit, 1 if name == "multiply" else -1)
    elif name not in ("and", "or"):
        zero = any(not isinstance(number, Data) and number == 0 for number in (a, b))  # the same in every unit
        if x.unit != y.unit and not zero:
            raise Contradiction(f"values in {show_unit(x.unit)} and {show_unit(y.unit)} cannot be added or compared")
        powers = (x.unit or y.unit) if name in ("add", "subtract") else {}
    axes, about, (left, right) = _together(x, y)
    if name == "divide" and np.any(right == 0):
        raise Contradiction("a division by zero")
    proportional = name in ("multiply", "divide") and x.zero_level == 0
    return Data(ARITHMETIC[name](left, right), axes, about, powers, 0.0 if proportional else None,
                list(dict.fromkeys(x.history + y.history)), x.skip_missing or y.skip_missing)


def power(x, exponent):
    if not isinstance(x, Data):
        return x ** (float(exponent.values) if isinstance(exponent, Data) else exponent)
    if isinstance(exponent, Data):
        exponent = exponent.values.item()
    return replace(x, values=x.values**exponent, unit={n: p * exponent for n, p in x.unit.items()}, zero_level=None)


def _function(name, function):
    def apply(x):
        _pure(x, name)
        return replace(x, values=function(x.values), zero_level=None) if isinstance(x, Data) else np.asarray(function(x)).item()
    return apply


def root(x):
    """Square root, also of complex numbers."""
    if not isinstance(x, Data):
        return np.sqrt(complex(x)).item() if isinstance(x, complex) else math.sqrt(x)
    if not np.iscomplexobj(x.values) and np.any(x.values < 0):
        raise Contradiction("the square root of a negative number")
    return replace(power(x, 0.5), values=np.sqrt(x.values))


def _same_unit(function):
    def apply(x):
        return replace(x, values=function(x.values)) if isinstance(x, Data) else np.asarray(function(x)).item()
    return apply


def choose(condition, a, b):
    """a where the condition holds, and b elsewhere."""
    if not isinstance(condition, Data):
        return a if condition else b
    both = arithmetic("add", a, b)  # checks that a and b can stand in the same place
    axes, about, (_, which) = _together(both, condition)

    def spread(x):
        x = x if isinstance(x, Data) else Data(np.asarray(x))
        return _together(replace(both, values=np.empty([about[n].size for n in axes]), axes=axes, about=about), x)[2][1]
    return replace(both, values=np.where(which, spread(a), spread(b)), axes=axes, about=about)


# ---- along an axis ------------------------------------------------------------------------

def _without(x, name, values, **changes):
    return replace(x, values=values, axes=[n for n in x.axes if n != name],
                   about={n: a for n, a in x.about.items() if n != name}, **changes)


def _gaps(x, over):
    """Where values are missing. Without a statement about them in the claim, nothing can be computed."""
    if x.values.dtype.kind not in "fc":
        return None
    gaps = np.isnan(x.values)
    if not gaps.any():
        return None
    if not x.skip_missing:
        raise Unknown("there are missing values, and the claim does not state how they are treated")
    if gaps.all(axis=x.axis(over)).any():
        raise Contradiction("nothing is left to compute with, because all values are missing")
    return gaps


def total(x, over):
    gaps, axis = _gaps(x, over), x.axis(over)
    return _without(x, over, x.values.sum(axis=axis) if gaps is None else np.nansum(x.values, axis=axis))


def total_of_product(a, b, over):
    """The same as total(a * b, over), without storing all products."""
    if not (isinstance(a, Data) and isinstance(b, Data) and over in a.axes and over in b.axes):
        return total(arithmetic("multiply", a, b), over)
    if _gaps(a, over) is not None or _gaps(b, over) is not None:
        return total(arithmetic("multiply", a, b), over)
    small = [replace(x, values=np.zeros([1] * x.values.ndim), about={n: Axis(1) for n in x.axes}) for x in (a, b)]
    like = arithmetic("multiply", *small)
    for name in set(a.axes) & set(b.axes):
        if not a.about[name].same(b.about[name]):
            raise Contradiction(f"the values along {name} do not belong together: their number, labels, or times differ")
    number = {n: i for i, n in enumerate(like.axes)}
    axes = [n for n in like.axes if n != over]
    values = np.einsum(a.values, [number[n] for n in a.axes], b.values, [number[n] for n in b.axes],
                       [number[n] for n in axes], optimize=True)
    return replace(like, values=values, axes=axes, about={n: {**b.about, **a.about}[n] for n in axes})


def count(x, over):
    """The number of values that are not missing."""
    gaps, axis = _gaps(x, over), x.axis(over)
    if gaps is None:
        return _without(x, over, np.full(np.delete(x.values.shape, axis), x.values.shape[axis]), unit={},
                        zero_level=None)
    return _without(x, over, (~gaps).sum(axis=axis), unit={}, zero_level=None)


def _extreme(function):
    def extreme(x, over):
        return _without(x, over, function[_gaps(x, over) is not None](x.values, axis=x.axis(over)))
    return extreme


def sort(x, over, by=None):
    """Values in increasing order, or in the increasing order of other values. Missing values come last."""
    _gaps(x if by is None else by, over)
    about = {**x.about, over: Axis(x.about[over].size)}
    if by is None:
        return replace(x, values=np.sort(x.values, axis=x.axis(over)), about=about)
    axes, _, (values, keys) = _together(x, by)
    order = np.argsort(np.broadcast_to(keys, np.broadcast_shapes(values.shape, keys.shape)),
                       axis=axes.index(over), kind="stable")
    return replace(x, values=np.take_along_axis(np.broadcast_to(values, order.shape), order, axes.index(over)),
                   axes=axes, about={**by.about, **about})


def _regular(x, over, step):
    x.axis(over)
    if x.about[over].step is None:
        raise Contradiction(f"{step} needs continuous {over}, but parts were left out, or its rate is not stated")


def shift(x, over, by, fill=0):
    """Values moved along an axis by a number of positions. What comes in at the end is the fill."""
    _regular(x, over, "a shift")
    steps = float(_pure(by, "a shift").values) if isinstance(by, Data) else by
    by = int(steps)
    if by != steps:
        raise Contradiction("a shift needs a whole number of positions")
    values = np.moveaxis(np.full_like(x.values, fill), x.axis(over), 0)
    source, size = np.moveaxis(x.values, x.axis(over), 0), x.about[over].size
    if abs(by) < size:
        values[max(by, 0):size + min(by, 0)] = source[max(-by, 0):size - max(by, 0)]
    return replace(x, values=np.moveaxis(values, 0, x.axis(over)))


def recur(x, over, inputs, outputs):
    """y(n) = inputs[0] x(n) + inputs[1] x(n - 1) + ... + outputs[0] y(n - 1) + outputs[1] y(n - 2) + ...

    Everything before the first value is 0. With inputs [1] and outputs [1], this is the running total.
    """
    if np.isnan(x.values).any():
        raise Unknown("a recursion is not defined for data with missing values")
    _regular(x, over, "a recursion")
    b, a = ([float(_pure(w, "a weight").values) if isinstance(w, Data) else w for w in weights]
            for weights in (inputs, outputs))
    return replace(x, values=lfilter(b, [1.0] + [-w for w in a], x.values, axis=x.axis(over)), zero_level=None)


# ---- select, group, and rearrange ---------------------------------------------------------

class _Joined:
    """Labels of selected combinations, made only when asked for (there can be hundreds of thousands)."""

    def __init__(self, labels, places):
        self.labels, self.places = labels, places

    def __len__(self):
        return len(self.places[0])

    def __getitem__(self, i):
        if i >= len(self):
            raise IndexError(i)
        return "|".join(str(l[p[i]]) if l is not None else str(p[i]) for l, p in zip(self.labels, self.places))


def select(x, condition, name=None):
    """The values for which a condition holds. A condition on several axes joins them to one new axis."""
    axes = condition.axes
    for n in axes:
        x.axis(n)
        if not x.about[n].same(condition.about[n]):
            raise Contradiction(f"the condition does not belong to the same {n}")
    places = np.nonzero(condition.values)
    if not len(places[0]):
        raise Contradiction("nothing is left, because no value fulfills the condition")
    name = name or axes[0]
    labels = [x.about[n].labels for n in axes]
    if len(axes) == 1:
        labels = None if labels[0] is None else [labels[0][i] for i in places[0]]
    else:
        labels = _Joined(labels, places)
    order = [x.axes.index(n) for n in axes] + [i for i, n in enumerate(x.axes) if n not in axes]
    values = x.values.transpose(order)[places]
    rest = [n for n in x.axes if n not in axes]
    at = min(x.axes.index(n) for n in axes)
    return replace(x, values=np.moveaxis(values, 0, at), axes=rest[:at] + [name] + rest[at:],
                   about={**{n: x.about[n] for n in rest}, name: Axis(len(places[0]), labels)})


def pick(x, over, index):
    """The values at stated positions along an axis, counted from 0. The axes of the positions replace the axis."""
    size, axis = x.about[over].size if over in x.axes else 0, x.axis(over)
    index = _pure(index, "a position") if isinstance(index, Data) else Data(np.asarray(index))
    places = np.asarray(index.values, dtype=float)
    if np.any(places != np.floor(places)):
        raise Contradiction("a position is not a whole number")
    if np.any(places < 0) or np.any(places >= size):
        raise Contradiction(f"a position along {over} is outside of the data, which have {size}")
    places = places.astype(int)
    if set(index.axes) & (set(x.axes) - {over}):
        rows = replace(x, values=np.moveaxis(x.values, axis, -1), axes=[n for n in x.axes if n != over] + [over])
        if not set(index.axes) <= set(rows.axes) - {over}:
            raise Unknown("positions that differ between rows can pick one value of each row only")
        blank = _without(rows, over, np.empty(rows.values.shape[:-1]))
        places = np.broadcast_to(_together(blank, replace(index, values=places))[2][1], blank.values.shape)
        return replace(blank, values=np.take_along_axis(rows.values, places[..., None], -1)[..., 0])
    rest = {n: a for n, a in x.about.items() if n != over}
    return replace(x, values=np.take(x.values, places, axis=axis),
                   axes=x.axes[:axis] + index.axes + x.axes[axis + 1:], about={**rest, **index.about})


def join(pieces, over):
    """Data put end to end along an axis, e.g. the recordings of one animal. The times do not go on across the ends."""
    first, axis = pieces[0], pieces[0].axis(over)
    for x in pieces[1:]:
        if x.axes != first.axes or x.unit != first.unit or any(
                not x.about[n].same(first.about[n]) for n in x.axes if n != over):
            raise Contradiction(f"only data with the same unit, axes, and labels can be joined along {over}")
    values = np.concatenate([x.values for x in pieces], axis=axis)
    return replace(first, values=values, about={**first.about, over: Axis(values.shape[axis])},
                   history=list(dict.fromkeys(h for x in pieces for h in x.history)) + ["join"])


def rename(x, old, new):
    """The same values with another name for an axis, e.g. to compare every region with every other region."""
    x.axis(old)
    if new in x.axes:
        raise Unknown(f"the data already have an axis {new!r}")
    return replace(x, axes=[new if n == old else n for n in x.axes],
                   about={new if n == old else n: a for n, a in x.about.items()})


def match(x, over, like, absent_is_missing=False):
    """Values in the order of the labels of other data. Every label has to occur once, or not at all if that is allowed."""
    x.axis(over), like.axis(over)
    own, wanted = list(x.about[over].labels or []), list(like.about[over].labels or [])
    if not own or len(set(own)) < len(own):
        raise Unknown(f"the labels along {over} are missing or occur several times")
    place = {label: i for i, label in enumerate(own)}
    absent = [label for label in wanted if label not in place]
    if not wanted or absent and (not absent_is_missing or len(absent) == len(wanted)):
        raise Missing(f"values for {over} {', '.join(map(str, absent[:5]))}")
    y = pick(x, over, Data(np.array([place.get(w, 0) for w in wanted]), [over], {over: like.about[over]}))
    if not absent:
        return y
    there = np.array([w in place for w in wanted]).reshape([-1 if n == over else 1 for n in y.axes])
    return replace(y, values=np.where(there, y.values, np.nan))


def occurs(x, over, like):
    """Whether every label along an axis also occurs in other data, e.g. the genes that both datasets contain."""
    x.axis(over), like.axis(over)
    own, other = list(x.about[over].labels or []), set(like.about[over].labels or [])
    if not own or not other:
        raise Unknown(f"the labels along {over} are missing")
    return Data(np.array([label in other for label in own]), [over], {over: x.about[over]})


def positions(first, last, over, start=0, step=None):
    """The whole numbers from first up to, but not including, last, along a new axis."""
    first, last = (int(v.values) if isinstance(v, Data) else int(v) for v in (first, last))
    if last <= first:
        raise Contradiction("a range of positions is empty")
    number = {k: float(v.values) if isinstance(v, Data) else v for k, v in (("start", start), ("step", step))}
    about = Axis(last - first, unit=show_unit(step.unit) if isinstance(step, Data) else "1", **number)
    return Data(np.arange(first, last), [over], {over: about})


def _along(attribute):
    def ask(x, over):
        x.axis(over)
        about = x.about[over]
        if attribute != "size":
            _regular(x, over, "a time")
            return Data(np.asarray(getattr(about, attribute)), unit=unit(about.unit))
        return about.size
    return ask


def mark(x, step=None, like=None, zero_level=None):
    """Record a step in the history, and state what is known about the zero of the result."""
    history = x.history + [step] if step else x.history
    return replace(x, history=history, zero_level=like.zero_level if like is not None else zero_level)


def require(condition, message):
    """A rule of a definition: without it, the answer is that the figure and the meanings disagree."""
    if not (bool(np.all(condition.values)) if isinstance(condition, Data) else condition):
        raise Contradiction(message)


def known(condition, message):
    """A condition for the definition to apply at all: without it, the checker cannot tell."""
    if not condition:
        raise Unknown(message)


def random(over, sizes, seed):
    """Random numbers from 0 up to, but not including, 1. They are the same whenever the seed is the same."""
    names, sizes = ([x] if not isinstance(x, list) else x for x in (over, sizes))
    sizes = [int(v.values) if isinstance(v, Data) else int(v) for v in sizes]

    def flat(x):
        return [n for part in x for n in flat(part)] if isinstance(x, list) else [x]
    return Data(np.random.default_rng(flat(seed)).random(sizes), list(names),
                {name: Axis(size) for name, size in zip(names, sizes)})


STEPS = {
    "sum": total, "count": count, "smallest": _extreme((np.min, np.nanmin)), "largest": _extreme((np.max, np.nanmax)),
    "sort": sort, "shift": shift, "recur": recur, "select": select, "pick": pick, "rename": rename,
    "match": match, "occurs": occurs, "positions": positions, "random": random, "choose": choose,
    "size": _along("size"), "start": _along("start"), "step": _along("step"),
    "abs": _same_unit(np.abs), "real": _same_unit(np.real), "imaginary": _same_unit(np.imag), "sqrt": root,
    **{n: _function(n, f) for n, f in (("exp", np.exp), ("log", np.log), ("sin", np.sin), ("cos", np.cos),
                                       ("tan", np.tan), ("floor", np.floor))},
    "mark": mark, "require": require, "known": known,
    "quantity": lambda value, name: Data(np.asarray(value), unit=unit(name)),
    "zero_level": lambda x: x.zero_level,
    "has": lambda x, step: any(str(h).startswith(step) for h in x.history),
    "axes": lambda x: list(x.axes),
    "has_axes": lambda x, over: sorted(x.axes) == sorted(over),
}
