"""Access to stated meanings.

A meaning is a mapping with "value", "source", and "confirmed_by". Instead of "value" it can
have "any_of", a list of values, when the statement allows several interpretations.
The checker never picks one of them: it computes the claim for each (SPEC K6, K7).
"""


class Missing(Exception):
    """A meaning that is needed is not stated."""


class Contradiction(Exception):
    """The data, a rule, or a label contradicts a stated meaning."""


class Unknown(Exception):
    """The claim cannot be computed (e.g., unknown operation)."""


class Ambiguous(Exception):
    """A meaning allows several values, and none has been chosen yet."""

    def __init__(self, path, options):
        super().__init__(path)
        self.path, self.options = path, options


class Meanings:
    """The description given by a loader, read under one interpretation."""

    def __init__(self, description, choice=None, place=""):
        self.description = description
        self.choice = dict(choice or {})
        self.used = {}
        self.place = place

    def part(self, name):
        """The meanings of one of several datasets. What is used of them is recorded here."""
        own = Meanings(self.description[name], place=f"{self.place}{name}.")
        own.choice, own.used = self.choice, self.used
        return own

    def _node(self, keys):
        node = self.description
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                raise Missing(self.place + ".".join(map(str, keys)))
            node = node[key]
        return node

    def has(self, *keys):
        try:
            return self._node(keys) is not None
        except Missing:
            return False

    def plain(self, *keys, default=None):
        """A part of the description that is not itself a meaning (e.g., the list of axes)."""
        try:
            return self._node(keys)
        except Missing:
            return default

    def get(self, *keys):
        """The value of a meaning. It is recorded as relied on."""
        path = self.place + ".".join(map(str, keys))
        node = self._node(keys)
        if not isinstance(node, dict) or not ({"value", "any_of"} & set(node)):
            raise Missing(path)
        return self._value(path, node, node.get("source"), node.get("confirmed_by"))

    def get_for(self, observation, *keys):
        """Like get, but the meaning can refer to a property that is stated for every observation."""
        node = self.plain(*keys)
        if isinstance(node, dict) and "property" in node:
            return self.observation(observation, node["property"])
        return self.get(*keys)

    def observation(self, name, prop):
        """A property of an observation. Source and confirmation are stated once per property."""
        path = f"{self.place}observations.{name}.{prop}"
        node = self._node(("observations", name, prop))
        about = self.plain("properties", prop, default={})
        node = node if isinstance(node, dict) else {"value": node}
        return self._value(path, node, node.get("source", about.get("source")),
                           node.get("confirmed_by", about.get("confirmed_by")),
                           record=f"{self.place}observations.*.{prop}")

    def _value(self, path, node, source, confirmed_by, record=None):
        if "any_of" in node:
            if path not in self.choice:
                raise Ambiguous(path, node["any_of"])
            value = self.choice[path]
        else:
            value = node.get("value")
        if value is None:
            raise Missing(path)
        if not source:
            raise Missing(f"source of {record or path}")
        self.used[record or path] = {"source": source, "confirmed_by": confirmed_by,
                                     **({} if record else {"value": value})}
        return value
