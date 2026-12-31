"""Find lab-internal details in the files of a public repository.

Usage: python tools/check_internal.py [folder]

Checks all files tracked by git (or, outside a git repository, all files in the folder)
for typical internal details. Exits with 1 if it finds any. A line that is meant to
stay is marked with "internal-ok". The check cannot recognize names or unpublished
results, so it does not replace reading the diff.
"""

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "Windows path": r"(?<![A-Za-z])[A-Za-z]:[\\/](?![\\/])\w",
    "network share": r"(?<![\\\w])\\\\[A-Za-z0-9][\w.-]+\\\w|\bsmb://\w",
    "home folder": r"/(?:home|Users)/[A-Za-z0-9_.-]+",
    "private network address": r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
    "e-mail address": r"\b(?!noreply@)[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b",
    "credential": r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?i:\b(?:password|passwd|secret|api_key|token)\b\s*[:=]\s*['\"][^'\"\s]{6,}['\"])",  # internal-ok
}
MARK = "internal-ok"


def find(text):
    """Return (line number, kind) for every line with an internal detail."""
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        if MARK not in line:
            hits += [(number, kind) for kind, pattern in PATTERNS.items() if re.search(pattern, line)]
    return hits


def files(folder):
    git = subprocess.run(["git", "-C", str(folder), "ls-files", "-z", "--cached", "--others",
                          "--exclude-standard"], capture_output=True, check=False)
    if git.returncode == 0:
        return [folder / name for name in git.stdout.decode().split("\0") if name]
    return [path for path in folder.rglob("*") if path.is_file()]


def main(folder="."):
    found = 0
    for path in files(Path(folder)):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"{path}: not a text file, please check by eye")
            continue
        for number, kind in find(text):
            # The text itself is not printed, because the log of a public repository is public.
            print(f"{path}:{number}: {kind}")
            found += 1
    print(f"{found} internal detail(s) found")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
