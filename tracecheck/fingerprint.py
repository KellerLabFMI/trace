"""Fingerprints of values (SPEC, section 3).

A fingerprint is calculated from the values as loaded, not from the bytes of a file. The rule is
fixed, because fingerprints are compared between programs and over years:

1. Numbers (also logical values) are converted to 64-bit floats, little endian, in row-major
   order. Every NaN is replaced by the same NaN, and -0 by 0.
2. The digest of a variable in one recording is the SHA-256 of the line "shape:<n1>,<n2>,..."
   followed by a newline and these bytes. Text is hashed as "text:" and a newline, followed by
   the JSON list of the strings in UTF-8 (no added spaces, no ASCII escapes).
3. The fingerprint of a recording is the SHA-256 of the lines "<variable> <digest>", sorted.
4. The fingerprint of a dataset is the SHA-256 of the lines "<recording> <fingerprint>", sorted.

Lines end with a newline, and digests are written in lower-case hexadecimal.
Limit: whole numbers above 2**53 are not exact as 64-bit floats and are refused.
"""

import hashlib
import json

import numpy as np


def value_digest(values):
    array = np.asarray(values)
    if array.dtype.kind in "US" or array.dtype == object:
        strings = [str(v) for v in array.ravel().tolist()]
        body = json.dumps(strings, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(b"text:\n" + body).hexdigest()
    if array.dtype.kind not in "biuf":
        raise TypeError(f"cannot fingerprint values of type {array.dtype}")
    if array.dtype.kind in "iu" and array.size and max(abs(int(array.max())), abs(int(array.min()))) > 2**53:
        raise ValueError("whole numbers above 2**53 are not exact as 64-bit floats")
    numbers = np.array(array, dtype="<f8", order="C") + 0.0
    numbers[np.isnan(numbers)] = np.nan
    digest = hashlib.sha256(("shape:" + ",".join(map(str, array.shape)) + "\n").encode())
    digest.update(numbers.tobytes(order="C"))
    return digest.hexdigest()


def _combine(digests):
    lines = "".join(sorted(f"{name} {digest}\n" for name, digest in digests.items()))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def recording_fingerprint(loader, observation, variables=None):
    variables = variables or loader.describe()["variables"]
    return _combine({v: value_digest(loader.read(v, observation)[0]) for v in variables
                     if loader.has(v, observation)})


def dataset_fingerprint(loader):
    """Fingerprint of the dataset, and of each recording."""
    recordings = {str(o): recording_fingerprint(loader, o) for o in loader.describe()["observations"]}
    return _combine(recordings), recordings
