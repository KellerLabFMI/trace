# Trace

Trace checks whether a figure follows from the data and their stated meanings, without the analysis code. `SPEC.md` is the specification, and everything else follows from it.

## Rules

1. **This repository is public, including its history.** Nothing lab-internal goes in, not even temporarily: no paths, server or computer names, user names, e-mail addresses, credentials, unpublished results, or identifiers of real animals, recordings, or datasets. Anything of this kind belongs in a lab's own private configuration. Examples and tests use made-up data.
2. Before every commit, run `python tools/check_internal.py`. It finds typical cases, but not all of them, so read the diff as well.
3. Trace names no file format, language, or folder structure as a requirement. What is specific to one lab goes into that lab's loader, which lives in its own repository.
4. The checker does not depend on a proof assistant.
5. Changes go through a pull request.
