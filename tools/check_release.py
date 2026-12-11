#!/usr/bin/env python3
"""Check that a release tag and the tree agree before anything is published.

PyPI refuses a second upload of a version, so a tag that disagrees with
``pyproject.toml`` cannot be repaired by re-tagging: the version is burned and
the release has to move on. The publish workflow therefore runs this check
before it builds, and the same script answers the question locally:

    tools/check_release.py               # tree only
    tools/check_release.py --tag v0.1.0  # the tag a release is being cut from
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)
CHANGELOG_HEADING = re.compile(r"^##\s+\[?v?(\d+\.\d+\.\d+[0-9a-zA-Z.]*)\]?", re.MULTILINE)


def declared_version() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    match = VERSION.search(text)
    if match is None:
        raise SystemExit("pyproject.toml declares no static version")
    return match.group(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="tag being released, e.g. v0.1.0")
    args = parser.parse_args()

    version = declared_version()
    problems: list[str] = []

    if args.tag is not None:
        tag = args.tag.lstrip("v")
        if tag != version:
            problems.append(f"tag {args.tag} does not match version {version}")

    changelog = ROOT / "CHANGELOG.md"
    if not changelog.is_file():
        problems.append("CHANGELOG.md is missing")
    else:
        headings = CHANGELOG_HEADING.findall(changelog.read_text())
        if version not in headings:
            problems.append(f"CHANGELOG.md has no `## {version}` section")

    readme = (ROOT / "README.md").read_text()
    if f"`{version}`" not in readme:
        problems.append(f"README.md's compatibility table does not mention {version}")

    if problems:
        for line in problems:
            print(f"  - {line}")
        return 1
    print(f"release {args.tag or version}: version, changelog and README agree on {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
