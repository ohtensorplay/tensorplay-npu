#!/usr/bin/env python3
"""Check commit messages against this repository's shape.

Every commit on ``main`` reads as ``type(scope): summary`` with the type and
scope from the lists below, so the history can be grouped and the release notes
written from it. The check runs in two places: as a ``commit-msg`` hook through
``tools/check_commits.py --message-file``, and over a pull request's range in
CI.

Usage:
    tools/check_commits.py --range origin/main..HEAD
    tools/check_commits.py --message-file .git/COMMIT_EDITMSG
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

TYPES = (
    "build",
    "chore",
    "ci",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "release",
    "revert",
    "style",
    "test",
)
SCOPES = (
    "allocator",
    "bench",
    "build",
    "ci",
    "compiler",
    "deps",
    "docs",
    "kernels",
    "npu",
    "release",
    "runtime",
    "test",
)
SUBJECT = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[a-z0-9_,\-/ ]+)\))?!?: (?P<summary>\S.*)$"
)
MAX_SUBJECT = 72


def complaints(message: str) -> list[str]:
    header = message.strip().splitlines()[0] if message.strip() else ""
    if header.startswith("Merge "):
        return []
    match = SUBJECT.match(header)
    if match is None:
        return [
            "header is not `type(scope): summary`; "
            f"types: {', '.join(TYPES)}"
        ]
    problems: list[str] = []
    if match.group("type") not in TYPES:
        problems.append(f"unknown type {match.group('type')!r}")
    scope = match.group("scope")
    if scope is not None and scope not in SCOPES:
        problems.append(
            f"unknown scope {scope!r}; allowed: {', '.join(SCOPES)}"
        )
    if len(header) > MAX_SUBJECT:
        problems.append(f"header is {len(header)} characters, over {MAX_SUBJECT}")
    if match.group("summary").rstrip().endswith("."):
        problems.append("summary ends with a period")
    return problems


def from_range(rev_range: str) -> list[tuple[str, str]]:
    out = subprocess.run(
        ["git", "log", "--format=%H%x00%B%x00", "--no-merges", rev_range],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    fields = [field for field in out.split("\x00") if field.strip()]
    return [(fields[i][:12], fields[i + 1]) for i in range(0, len(fields) - 1, 2)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--range", dest="rev_range", help="git revision range to check")
    parser.add_argument("--message-file", help="single message file to check")
    args = parser.parse_args()

    if not args.rev_range and not args.message_file:
        parser.error("pass --range or --message-file")

    entries: list[tuple[str, str]] = []
    if args.message_file:
        with open(args.message_file, encoding="utf-8") as handle:
            entries.append(("message", handle.read()))
    if args.rev_range:
        try:
            entries.extend(from_range(args.rev_range))
        except subprocess.CalledProcessError as exc:  # pragma: no cover - git missing
            print(f"cannot read {args.rev_range}: {exc}")
            return 1

    failed = 0
    for label, message in entries:
        problems = complaints(message)
        if problems:
            failed += 1
            print(f"{label}: {message.strip().splitlines()[0] if message.strip() else ''}")
            for problem in problems:
                print(f"  - {problem}")
    if failed:
        print(f"{failed} of {len(entries)} message(s) violate the commit shape")
        return 1
    print(f"{len(entries)} commit message(s) conform")
    return 0


if __name__ == "__main__":
    sys.exit(main())
