# Trace

**T**yped **R**aw-data **A**nd **C**laim **E**quivalence

Trace checks whether a figure follows from the data and from what the data are stated to mean, without reading the analysis code.

An analysis can be computed correctly and still be wrong, because the data mean something other than what the analyst assumed. For example, a trace is taken as dF/F when it is F/F0, or cells are counted as if they were animals. The code runs, and reading it does not reveal the error.

Trace needs three things: data with stated meanings, a claim that says what the figure shows, and the numbers behind the figure. A small fixed checker recomputes the numbers from the first two and compares them with the third. Its answer is **consistent**, **inconsistent**, or **cannot tell**, and in the last case it names what is missing.

The name describes the check. *Typed* means that every value comes with a stated meaning, such as its unit, how it was normalized, and what it was measured in. *Equivalence* means that the claim of a figure has to match what the data and these meanings give.

Trace does not prescribe a file format, a programming language, or a folder structure. Each lab writes a loader for its own data. What the data have to provide is described in [SPEC.md](SPEC.md).

## Try it

```
conda create -n trace --override-channels -c conda-forge python numpy scipy pyyaml pytest pip
conda activate trace
pip install --no-deps -e .
tracecheck examples/response.yaml --loader examples.made_up:load
```

The example uses made-up data. `examples/made_up.py` shows what a loader provides, and `examples/response.yaml` is a claim. Without a claim, `tracecheck` tests the loader.

## Small checker, large library

The checker knows only basic steps, such as arithmetic, a sum along an axis, or sorting. Means, filters, and correlations are definitions made from these steps, in `tracecheck/definitions`. For example, this is the variance:

```
def variance(x, over="time"):
    n = count(x, over)
    require(n >= 2, "a variance needs at least two values")
    d = x - mean(x, over)
    return mark(sum(d * d, over) / (n - 1), "variance", zero_level=0)
```

A new kind of analysis needs a new definition, but no change to the checker. Definitions of a lab are given with `--definitions FOLDER`.

## Status

First version of the checker, for trials. It covers comparisons of two groups, with one value per unit (e.g., per animal) or with nested data (e.g., cells in animals, tested with a hierarchical bootstrap). What it does not know (e.g., more than two groups, or a test for every time point), it answers with "cannot tell".

`python -m tests.known_errors` introduces 15 errors into the example, one at a time. All of them are found, including 10 that leave every number of the figure correct. The checker was written with these errors in mind, so this does not show how many errors it finds in real figures.
