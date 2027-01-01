# Trace specification

Trace stands for Typed Raw-data And Claim Equivalence.

Version 0.2, draft, 2026-12-31. Nothing here is final. "Must" marks a requirement, "should" a recommendation.

## 1. Terms

| Term | What it is |
|---|---|
| Dataset | The data that a figure is based on, in whatever form they are stored |
| Variable | A named set of values in the dataset (e.g., activity, running speed) |
| Axis | What a variable runs along (e.g., animal, recording, cell, time) |
| Meaning | A statement needed to interpret the values that cannot be inferred from the values themselves |
| Loader | A small program, written by the lab, that gives the checker access to the dataset |
| Claim | A description of what a figure shows, as data and not as code |
| Result | The numbers that are plotted or reported |
| Checker | The fixed program that computes the claim from the dataset and compares it with the result |

**What "raw data" refers to.** In the name, raw data are the values in the dataset, before the analysis that leads to the figure. They may already have been processed (e.g., divided by a baseline), as long as this is stated.

**What counts as a meaning.** Would the statement change if the experiment had been different, but the files contained identical bytes? If so, it is a meaning. If not, it is a computation. Meanings are of three kinds: (a) reference (what an identifier, field, or code refers to), (b) scale and convention (unit, sign, time base, and baseline), and (c) design (which group is the control, when the treatment was given, and which observations are independent).

## 2. What the data must provide

**D1. Identity.** The dataset has a permanent identifier and a version. The same identifier and version always refer to the same values.

**D2. Access by name.** Every value used can be reached by the name of its variable and its position along named axes. "The third column" is not sufficient.

**D3. Observations.** Every animal, recording, cell, or other unit has an identifier that does not depend on its position, and it is stated which unit belongs to which (e.g., this cell to this animal).

**D4. Quantity.** For every variable used it is stated what was measured, in which unit, and how the values were processed before they were stored (e.g., divided by a baseline, filtered, or averaged).

**D5. Conditions.** For every observation it is stated which condition it belongs to. A condition must not be implied by the order of recordings or by a file name.

**D5a. States.** Where only part of a recording is used because of what happened during it (e.g., quiet rest), it is stated how this state is defined: from which trace, with which limit and unit, and with which margin.

**D6. Time.** Where time matters, the unit and the zero point are stated. If times are sample numbers, the sampling rate they refer to is stated as well, for every recording if it can differ. Variables that share a time axis have the same rate and length, unless one of them states its own rate.

**D7. Gaps.** Missing values are marked as missing. Excluded observations are listed with the reason.

**D8. Source.** Every meaning states where it comes from (e.g., copied from the acquisition system, written by the processing code, or entered by a person) and who confirmed it. An unconfirmed meaning is allowed, but is marked as such.

**D9. Ambiguous terms.** Where a term has several definitions in use (e.g., dF/F), the meaning states which one applies. A definition says what something is, in positive terms, and does not rely on a list of what it is not. A list of known misreadings can be added where one is common.

Not required are a particular file format, database, language, or folder structure. Meanings may be stored in the data file or next to it, as long as they carry the identifier and version of the dataset.

## 3. The loader

The loader is the only part that knows how a lab stores its data. It must answer three requests:

| Request | Answer |
|---|---|
| Identify | identifier, version, and a fingerprint of the values |
| Describe | all variables with their axes and meanings, and all observations with their conditions |
| Read | the values of one variable for selected observations, with the labels of every axis |

**L1. The loader does not analyze.** It must not filter, normalize, average, or leave out data. Otherwise an error could hide in the loader, where Trace does not look.

**L2. Changes are declared.** If the loader has to change values (e.g., convert a unit), it states this as a meaning.

**L3. Missing means missing.** If a meaning is not available, the loader says so. It does not guess or fill in a default.

**L4. The loader only reads.** It must not change the dataset.

**L5. The loader is tested.** Every loader has to pass the tests that come with Trace (`test_loader`). They cannot show L1, so the loader has to be read for that. The report of a check names the loader and its version.

The fingerprint is calculated from the values as they are loaded, and not from the bytes of the file. The exact rule is stated in `tracecheck/fingerprint.py` and does not change. It thus remains the same when the file format changes.

## 4. The claim

A claim states, for one panel of a figure:

1. the dataset, with identifier and version,
2. the observations used, selected by condition and not by position,
3. the steps, in order, and whether several recordings of a unit are averaged after these steps or joined before one of them,
4. the unit of statistics (e.g., the animal) and the test,
5. the text of the panel and its legend,
6. the result, as numbers, and
7. the tolerance within which the recomputed numbers have to agree.

**C1.** A claim contains no code. It uses only definitions from the library.

**C2.** A claim is written from the figure and its legend, and not from the analysis code. Otherwise it would carry over the assumptions that Trace is meant to test. The claim states who or what wrote it, and whether they had seen the code.

**C3.** The tolerance is set before the comparison.

**C4.** Where chance is involved (e.g., a bootstrap), the claim states the number of repetitions, and the tolerance accounts for it. The checker always draws the same random numbers.

**C5.** If there are missing values, the claim states how they are treated (`missing: skip` leaves them out of averages).

**C6. Tables.** A figure can also rest on tables, e.g. one value per gene and cell type, possibly from several datasets. Such a claim lists its datasets and names the variables it uses and the result of every step. A later step refers to them with `$name`. There are no groups of observations. A test that treats the members of an axis as independent (e.g., genes) is listed in the report, next to what the dataset states about them.

A made-up example:

```yaml
trace: 0.2
panel: 2B
dataset: {id: example-0001, version: 1}
use: activity
groups:
  control: {condition: control}
  treated: {condition: drug}
steps:
  - align: {to: stimulus, window_s: [-1, 2]}
  - subtract_baseline: {window_s: [-1, 0]}
  - mean: {over: [time], window_s: [0, 1]}
  - mean: {over: [trial, cell]}
compare: {unit: animal, test: paired t}
text: >
  Mean activity (F/F0, change from baseline) of all cells in the first second after stimulus onset,
  in control and treated animals.
labels:
  activity: variables.activity
  F/F0: variables.activity
  cells: axes.cell
  stimulus onset: variables.stimulus
  control: conditions.control
  treated: conditions.drug
states: {greater: treated, than: control, in_every_unit: true, p_below: 0.001}
result: {mean.control: 0.251, mean.treated: 0.491, change: 0.241, n.control: 6, n.treated: 6}
tolerance: {absolute: 0.002}
written_by: {name: made-up person, saw_code: false}
```

This claim and its data are in the folder `examples`. `labels` traces the words of the text to meanings (K5), `states` repeats what the text concludes, and `result` can contain `n`, `mean`, `median`, `sem`, `value`, and `change` for groups and units, as well as `statistic` and `p`.

A made-up example of a claim about tables (the entries `labels`, `tolerance`, and `written_by` are left out here):

```yaml
trace: 0.3
panel: 1A
datasets:
  genes: {id: example-0002, version: 1}
  atlas: {id: example-0003, version: 1}
use:
  p: {dataset: genes, variable: risk}
  n: {dataset: genes, variable: length}
  e: {dataset: atlas, variable: expression, axes: {type: {class: neuron}}}
steps:
  - specific: {share: {x: $e, over: type}}
  - both: {in_common: {x: $specific, over: gene, others: [$p]}}
  - risk: {in_order_of: {x: $p, over: gene, other: $both}}
  - hit: {passes_fdr: {p: $risk, over: gene, rate: 0.05}}
  - length: {in_order_of: {x: $n, over: gene, other: $both}}
  - groups: {quantile_bin: {x: $length, over: gene, bins: 10}}
  - set: {matched_sets: {x: $both, in_set: $hit, bins: $groups, over: gene, repetitions: 10000, seed: 0}}
text: The risk genes are more specific to type A than random genes of similar length.
states: [{larger: set.fold.type A, than: 1}]
result: {set.fold.type A: 1.5, set.p.type A: 0.002}
```

## 5. The checker

The checker is one fixed program. It does not change from figure to figure.

**K1. Small core.** The core contains only basic steps: read a variable or a stated meaning; arithmetic, comparison, and simple functions; select, pick, and match values by position, property, or label; sum, count, smallest, and largest value along an axis; sort; shift; a recursion along an axis; and random numbers with a stated start value. A step is added only if something cannot be expressed with those that exist. Names of analyses (e.g., mean, filter, or correlation) do not occur in the core.

**K2. Definitions on top.** Everything else is a definition, i.e., a named combination of basic steps and of other definitions. A definition states its version, one sentence that says what it computes, its formula, examples with known answers or the test that compares it with an independent computation, and who confirmed it. A formula can use nothing but basic steps and definitions, and always ends. Definitions of general use belong to Trace, and those of one lab to that lab. The library can thus grow without a change to the core, and an unknown analysis is a definition that has yet to be written, and not a limit of the checker.

A definition is written from the figure, its legend, and the methods, and not from the analysis code. Otherwise the check repeats the code. The statistical tests are definitions as well. They state whether they need the same or different units in the two groups, and the checker tests this.

**K3. Rules for meanings.** Before it computes anything, the checker tests whether each step is allowed for the stated meanings. For example, two variables with different units cannot be averaged, a normalized variable cannot be normalized again without saying so, a paired test needs pairs, and cells of the same animal are not independent animals.

Rules about units, axes, labels, missing values, and gaps in time belong to the basic steps, and every definition inherits them. A definition can add rules of its own. Trace takes the idea of a small trusted core from proof assistants such as Lean, but does not use or require one.

**K4. Test the meanings.** Where a meaning can be tested on the values, the checker does so (e.g., a variable divided by its median has a median of 1).

**K5. Words and conditions.** The checker traces every label, condition, and term in the panel and its legend to a meaning. A label that is traced to no meaning, or that is not among the names of its meaning, gives "cannot tell". Words of the text without a label are listed. It also compares all recorded properties between the conditions, and lists those that differ other than the intended one.

A restriction to a part of the data (e.g., only some cells) has to be named in the text as well.

**K6. No help from the result.** The checker must not use the result to choose between interpretations. Where a meaning allows several values, it computes the claim for each of them.

**K7. Answers.**

| Answer | When |
|---|---|
| Consistent | the result follows from the dataset, the stated meanings, and the claim |
| Inconsistent | the result does not follow under any interpretation that the stated meanings allow, or a stated meaning or a label is contradicted |
| Cannot tell | a meaning is missing, it allows several interpretations that lead to different answers, or no definition exists yet for a step. The answer names what is missing |

**K8. Report.** Every check produces a report with the answer, the identifier, version, and fingerprint of the dataset, the versions of checker and loader, all definitions with version, fingerprint, and confirmation, all meanings relied on, which of these are unconfirmed, every property that differs between the conditions, and remarks on the data that do not change the answer (e.g., time stamps that go backward).

**K9. Known errors as tests.** The checker is run regularly on a collection of known errors, both real ones and ones introduced on purpose. The fraction it finds is published with each version.

## 6. Levels

A lab can start with the first level.

| Level | Requirement |
|---|---|
| 1. Described | the data meet D1 to D9 and have a loader that passes the tests |
| 2. Checkable | in addition, every panel has a claim and its result as numbers |
| 3. Checked | in addition, every panel has a report, and all answers are published, including "inconsistent" and "cannot tell" |

## 7. When to check

A check should run every time a result is recorded for others to rely on, not only before a publication. It is repeated when something it relied on changes: the version of the dataset, a definition, the claim, or the checker. The report states what it relied on, so that a program can find the results that have to be checked again.

## 8. What Trace does not show

- **That a meaning is true.** If the wrong animal is recorded as treated, data and figure agree and are both wrong.
- **That the data were processed correctly before they entered the dataset.** The check starts at the dataset.
- **That the analysis was a good choice.** A consistent figure can still answer the wrong question.
- **Errors that do not affect the figure.** A pass covers one figure, not the dataset.

## 9. Open questions

1. How are meanings written, so that a program can test them: a fixed list of terms, or free definitions built from basic ones?
2. Claims about tables can use several datasets (C6). Should claims about recordings as well?
3. How is an image or an example trace checked, where there is no single number to compare?
4. Which basic steps are missing? The present ones are sufficient for averages, variance, baselines, windows around events, Butterworth and elliptic filters, correlations, linear regression, t and rank tests, and hierarchical bootstraps. Not yet tried are clustering, mixed models, and images. Tests for every time point and comparisons of more than two groups of recordings need a change to the form of the claim.
5. When members of an axis depend on each other (e.g., neighboring genes), at which point does a test that treats them as independent become "inconsistent"? At present, the report only lists it.
