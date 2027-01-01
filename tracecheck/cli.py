"""Command line: tracecheck claim.yaml --loader package.module:function [--data LOCATION] [--definitions FOLDER] [--report FILE]"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import yaml

from .check import check
from .library import Library
from .loader import test_loader

EXIT = {"consistent": 0, "inconsistent": 1, "cannot tell": 2}


def as_text(report):
    lines = [f"Panel {report['panel']}: {report['answer'].upper()}"]
    lines += [f"  - {reason}" for reason in report["reasons"]]
    if report.get("comparison"):
        lines += ["", "Number, in the figure, from the data"]
        lines += [f"  {r['number']}: {r['stated']:g}, {r['computed']:.5g}{'' if r['agrees'] else '  <- differs'}"
                  for r in report["comparison"]]
    if report.get("remarks"):
        lines += ["", "Remarks"] + [f"  {remark}" for remark in report["remarks"]]
    if report.get("differences"):
        lines += ["", "What else differs between the groups"]
        for d in report["differences"]:
            groups = "; ".join(f"{g}: {', '.join(v)}" for g, v in d.items() if g != "property")
            lines.append(f"  {d['property']} ({groups})")
    if report.get("unconfirmed"):
        lines += ["", "Meanings that nobody has confirmed"] + [f"  {path}" for path in report["unconfirmed"]]
    open_definitions = [n for n, d in (report.get("definitions") or {}).items() if not d["confirmed_by"]]
    if open_definitions:
        lines += ["", f"Definitions that nobody has confirmed: {', '.join(open_definitions)}"]
    if (report.get("written_by") or {}).get("saw_code"):
        lines += ["", "The author of the claim had seen the analysis code, so the check is not independent."]
    return "\n".join(lines)


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="tracecheck", description=__doc__)
    parser.add_argument("claim", nargs="?", help="claim (YAML); without it, only the loader is tested")
    parser.add_argument("--loader", required=True, help="function that returns the loader, as module:function")
    parser.add_argument("--data", action="append", default=[],
                        help="passed on to the loader, e.g. the location of the data. Once per dataset")
    parser.add_argument("--definitions", action="append", default=[], help="folder with further definitions")
    parser.add_argument("--report", help="write the full report to this file (JSON)")
    options = parser.parse_args(arguments)
    module, _, function = options.loader.partition(":")
    make = getattr(importlib.import_module(module), function)
    loaders = [make(data) for data in options.data] or [make()]
    if not options.claim:
        problems = [problem for loader in loaders for problem in test_loader(loader)]
        print("\n".join(problems) or "The loader passed all tests.")
        return 1 if problems else 0
    report = check(yaml.safe_load(Path(options.claim).read_text(encoding="utf-8")),
                   loaders if len(loaders) > 1 else loaders[0], Library(*options.definitions))
    print(as_text(report))
    if options.report:
        Path(options.report).write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return EXIT[report["answer"]]


if __name__ == "__main__":
    sys.exit(main())
