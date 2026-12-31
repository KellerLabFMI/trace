# Trace

**T**yped **R**aw-data **A**nd **C**laim **E**quivalence

Trace checks whether a figure follows from the data and from what the data are stated to mean, without reading the analysis code.

An analysis can be computed correctly and still be wrong, because the data mean something other than what the analyst assumed. For example, a trace is taken as dF/F when it is F/F0, or cells are counted as if they were animals. The code runs, and reading it does not reveal the error.

Trace needs three things: data with stated meanings, a claim that says what the figure shows, and the numbers behind the figure. A small fixed checker recomputes the numbers from the first two and compares them with the third. Its answer is **consistent**, **inconsistent**, or **cannot tell**, and in the last case it names what is missing.

The name describes the check. *Typed* means that every value comes with a stated meaning, such as its unit, how it was normalized, and what it was measured in. *Equivalence* means that the claim of a figure has to match what the data and these meanings give.

Trace does not prescribe a file format, a programming language, or a folder structure. Each lab writes a loader for its own data. What the data have to provide is described in [SPEC.md](SPEC.md).

Status: draft of the specification. There is no checker yet.
