"""Definitions: named combinations of basic steps (SPEC K2).

A definition is text, in a small part of the Python language: assignments, arithmetic, comparisons, "if" on stated
options, "for" with a fixed number of rounds, and calls of basic steps or of other definitions. It can neither
import nor open anything, and always ends, because a definition can only use those defined before it.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
import yaml

from . import core
from .meanings import Contradiction, Missing, Unknown

FOLDER = Path(__file__).parent / "definitions"
OPERATORS = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide", ast.Lt: "less",
             ast.LtE: "at most", ast.Gt: "greater", ast.GtE: "at least", ast.Eq: "equal", ast.NotEq: "not equal",
             ast.BitAnd: "and", ast.BitOr: "or"}
PLAIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
         ast.Div: lambda a, b: a / b, ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
         ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b,
         ast.NotEq: lambda a, b: a != b, ast.Is: lambda a, b: a is b, ast.IsNot: lambda a, b: a is not b}
ALLOWED = (ast.Assign, ast.AugAssign, ast.Return, ast.If, ast.For, ast.Expr, ast.Name, ast.Constant, ast.List,
           ast.Subscript, ast.UnaryOp, ast.BinOp, ast.BoolOp, ast.Compare, ast.Call, ast.keyword, ast.IfExp, ast.Load,
           ast.Store, ast.USub, ast.Invert, ast.Not, ast.And, ast.Or, ast.Pow, *OPERATORS, *PLAIN)


class Definition:
    def __init__(self, name, about):
        self.name, self.about = name, about
        missing = [key for key in ("version", "says", "formula") if key not in about]
        if not about.get("examples") and not about.get("tested_in"):
            missing.append("examples or tested_in")
        if missing:
            raise ValueError(f"the definition {name} does not state: {', '.join(missing)}")
        function, = ast.parse(about["formula"]).body
        if not isinstance(function, ast.FunctionDef) or function.name != about.get("called", name):
            raise ValueError(f"the formula of {name} has to start with: def {about.get('called', name)}(")
        self.body, arguments = function.body, function.args.args
        for node in (n for line in self.body for n in ast.walk(line)):
            if not isinstance(node, ALLOWED):
                raise ValueError(f"{name}: {type(node).__name__} is not part of the language of definitions")
        self.units = {a.arg: a.annotation.id for a in arguments if a.annotation}
        self.names = [a.arg for a in arguments]
        defaults = [ast.literal_eval(d) for d in function.args.defaults]
        self.defaults = dict(zip(self.names[len(self.names) - len(defaults):], defaults))
        self.calls = {n.func.id for line in self.body for n in ast.walk(line) if isinstance(n, ast.Call)}
        self.fingerprint = hashlib.sha256(about["formula"].strip().encode()).hexdigest()[:16]

    @property
    def compares(self):
        """For a test: whether both groups need the same units (paired) or different ones (unpaired)."""
        return self.about.get("compares")

    def state(self):
        """What the report says about the definition."""
        return {"version": self.about["version"], "fingerprint": self.fingerprint, "says": self.about["says"].strip(),
                "confirmed_by": self.about.get("confirmed_by")}

    def bind(self, given):
        """The arguments with their units. Raises TypeError if one is unknown or missing."""
        unknown, absent = set(given) - set(self.names), set(self.names) - set(given) - set(self.defaults)
        if unknown or absent:
            raise TypeError(f"unknown: {', '.join(sorted(unknown)) or 'none'}. "
                            f"Not stated: {', '.join(n for n in self.names if n in absent) or 'none'}")
        return {name: self._unit(name, given.get(name, self.defaults.get(name))) for name in self.names}

    def _unit(self, name, value):
        kind = self.units.get(name)
        if kind == "axes":
            return [value] if isinstance(value, str) else value
        if kind is None or value is None or isinstance(value, core.Data):
            return value
        if isinstance(value, list):
            return [self._unit(name, v) for v in value]
        return core.Data(np.asarray(float(value)), unit=core.unit(kind))


class Library:
    """The definitions of Trace, and those of a lab in further folders."""

    def __init__(self, *folders):
        self.definitions = {}
        for folder in (FOLDER, *folders):
            for path in sorted(Path(folder).glob("*.yaml")):
                for name, about in yaml.safe_load(path.read_text(encoding="utf-8")).items():
                    if name in self.definitions or name in core.STEPS or name in ("read", "stated", "label", "range"):
                        raise ValueError(f"{name} is defined twice")
                    self.definitions[name] = Definition(name, about)
        for name in self.definitions:
            self.uses(name)

    def uses(self, name, path=()):
        """The definition and all others that it uses. Fails if a definition uses itself."""
        if name in path:
            raise ValueError(f"{name} uses itself")
        found = {name}
        for other in self.definitions[name].calls:
            if other in self.definitions:
                found |= self.uses(other, (*path, name))
            elif other not in core.STEPS and other not in ("read", "stated", "label", "range", "len"):
                raise ValueError(f"{name} uses {other}, which is not defined")
        return found

    def compare(self, test, groups, over, sizes=None, **options):
        """The numbers that a test gives for two groups {name: values}, by name."""
        definition, (first, second) = self.definitions[test], groups
        more = {"sizes": sizes} if sizes else {}
        found = self.apply(test, None, a=groups[first], b=groups[second], over=over, **more, **options)
        return {name.format(a=first, b=second): float(x.values if isinstance(x, core.Data) else x)
                for name, x in zip(definition.about["gives"], found, strict=True)}

    def needs(self, name, options):
        """The meanings that a definition cannot do without, to name all missing ones at once."""
        return [tuple(part.format(**options) for part in path.split("."))
                for one in sorted(self.uses(name)) for path in self.definitions[one].about.get("needs", [])]

    def test(self):
        """Compute the examples of all definitions. Returns the problems."""
        problems = []
        for name, definition in self.definitions.items():
            for example in definition.about.get("examples") or []:
                given = {k: _made_up(v) if isinstance(v, dict) and "values" in v else v
                         for k, v in example["given"].items()}
                found = self.apply(name, None, **given)
                found = found.values if isinstance(found, core.Data) else np.asarray(found)
                if found.shape != np.shape(example["gives"]) or not np.allclose(found, example["gives"], atol=1e-12):
                    problems.append(f"{name}: an example gives {found.tolist()} instead of {example['gives']}")
        return problems

    def apply(self, name, context, *positional, **given):
        """Compute a definition."""
        definition = self.definitions[name]
        given.update(zip(definition.names, positional))
        try:
            bound = definition.bind(given)
        except TypeError as error:
            raise Unknown(f"{name}: {error}") from None
        return _Formula(self, context, bound).run(definition.body)[1]


def _made_up(about):
    values = np.array(about["values"], float)
    step = 1 / about["rate_hz"] if "rate_hz" in about else None
    axes = {n: core.Axis(size, None, 0.0, step if n == "time" else None, "s" if n == "time" else "1")
            for n, size in zip(about["axes"], values.shape)}
    return core.Data(values, about["axes"], axes, core.unit(about.get("unit", "1")), about.get("zero_level"))


class Context:
    """What a definition may ask for besides its arguments."""

    def __init__(self, meanings, read, observation=None):
        self.meanings, self.values, self.observation = meanings, read, observation

    def stated(self, *path):
        """A meaning, which can refer to a property that is stated for every observation."""
        return self.meanings.get_for(self.observation, *path)

    def label(self, x, over, prop):
        """A stated property of every member of an axis."""
        x.axis(over)
        self.meanings.get("axes", over, "members_meaning")
        found = [self.meanings.plain("axes", over, "members", name, prop) for name in x.about[over].labels]
        if not any(found):
            raise Missing(f"{prop} of the {over}s (axes.{over}.members.*.{prop})")
        return core.Data(np.array([str(f) for f in found]), [over], {over: x.about[over]})

    def read(self, variable):
        return as_data(self.meanings, variable, *self.values(variable))


def as_data(meanings, variable, values, labels, **more):
    """The values of a variable with everything that is stated about them."""
    axes, m = list(meanings.plain("variables", variable, "axes")), meanings
    values = np.asarray(values)
    if values.ndim != len(axes):
        values = np.squeeze(values)
    if values.ndim != len(axes):
        raise Contradiction(f"{variable} should have the axes {axes}, but has {values.ndim}")
    about = {}
    for name, size in zip(axes, values.shape):
        step = 1 / float(m.get("axes", name, "rate_hz")) if m.has("axes", name, "rate_hz") else None
        about[name] = core.Axis(size, labels.get(name), 0.0, step, "s" if step else "1")
    return core.Data(values.astype(float) if values.dtype.kind in "biuf" else values, axes, about,
                     core.unit(m.get("variables", variable, "unit")), **more)


class _Formula:
    def __init__(self, library, context, names):
        self.library, self.context, self.names = library, context, names

    def run(self, lines):
        """(whether a result was returned, the result)."""
        for line in lines:
            if isinstance(line, ast.Return):
                return True, self.value(line.value)
            if isinstance(line, ast.Assign):
                self.names[line.targets[0].id] = self.value(line.value)
            elif isinstance(line, ast.AugAssign):
                self.names[line.target.id] = self._combine(type(line.op), self.names[line.target.id],
                                                           self.value(line.value))
            elif isinstance(line, ast.Expr):
                self.value(line.value)
            elif isinstance(line, ast.If):
                done, result = self.run(line.body if self._decide(line.test) else line.orelse)
                if done:
                    return True, result
            elif isinstance(line, ast.For):
                for item in list(self.value(line.iter)):
                    self.names[line.target.id] = item
                    done, result = self.run(line.body)
                    if done:
                        return True, result
        return False, None

    def _decide(self, node):
        x = self.value(node)
        if isinstance(x, core.Data):
            if x.axes:
                raise Unknown("a decision needs a single value")
            return bool(x.values)
        return bool(x)

    @staticmethod
    def _combine(kind, a, b):
        if kind is ast.Pow:
            return core.power(a, b)
        if kind in OPERATORS and (isinstance(a, core.Data) or isinstance(b, core.Data)):
            if a is None or b is None:
                raise Unknown("a formula uses an option that is not stated")
            return core.arithmetic(OPERATORS[kind], a, b)
        return PLAIN[kind](a, b)

    def value(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return 3.141592653589793 if node.id == "pi" else self.names[node.id]
        if isinstance(node, ast.List):
            return [self.value(n) for n in node.elts]
        if isinstance(node, ast.Subscript):
            return self.value(node.value)[self.value(node.slice)]
        if isinstance(node, ast.BinOp):
            return self._combine(type(node.op), self.value(node.left), self.value(node.right))
        if isinstance(node, ast.Compare):
            return self._combine(type(node.ops[0]), self.value(node.left), self.value(node.comparators[0]))
        if isinstance(node, ast.BoolOp):
            stop = isinstance(node.op, ast.Or)
            return next((stop for n in node.values if self._decide(n) == stop), not stop)
        if isinstance(node, ast.IfExp):
            return self.value(node.body if self._decide(node.test) else node.orelse)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return not self._decide(node.operand)
            if isinstance(node.op, ast.USub):
                return self._combine(ast.Mult, self.value(node.operand), -1)
            return core.arithmetic("equal", self.value(node.operand), False)
        return self._call(node)

    def _call(self, node):
        name = node.func.id
        named = {k.arg: self.value(k.value) for k in node.keywords}
        if name == "sum" and isinstance(node.args[0], ast.BinOp) and isinstance(node.args[0].op, ast.Mult):
            product = node.args[0]
            return core.total_of_product(self.value(product.left), self.value(product.right), self.value(node.args[1]))
        values = [self.value(a) for a in node.args]
        if name in self.library.definitions:
            return self.library.apply(name, self.context, *values, **named)
        if name in ("read", "stated", "label"):
            return getattr(self.context, name)(*values, **named)
        if name in ("range", "len"):
            if name == "len":
                return len(values[0])
            rounds = float(getattr(values[0], "values", values[0]))
            if rounds != int(rounds):
                raise Unknown("the number of rounds is not a whole number")
            return range(int(rounds))
        return core.STEPS[name](*values, **named)
