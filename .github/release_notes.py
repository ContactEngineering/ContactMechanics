#!/usr/bin/env python3
"""
Print the section of CHANGELOG.md for one version, without its heading.

    python3 .github/release_notes.py 1.7.1

The section starts at the heading of the version, as towncrier writes it,
either "vX.Y.Z (date)" underlined with dashes or "# X.Y.Z (date)", and ends
before the next version heading. Exits with an error if there is no such
section or if it is empty: the change log has to be built before the
release is tagged (see "Releasing" in changelog.d/README.md).
"""

import re
import sys

HEADING = re.compile(r"^(?:#+\s+)?v?(\d+\.\d+\.\d+) \(.*\)\s*$")
UNDERLINE = re.compile(r"^[-=]+\s*$")


def release_notes(changelog, version):
    """The lines between the heading of `version` and the next version
    heading, without the underline of the heading and surrounding blank
    lines; None if `version` has no heading."""
    lines = changelog.splitlines()
    start = None
    for i, line in enumerate(lines):
        match = HEADING.match(line)
        if match is None:
            continue
        if start is not None:
            return "\n".join(lines[start:i]).strip("\n")
        if match.group(1) == version:
            start = i + 1
            # skip the underline of the heading
            if start < len(lines) and UNDERLINE.match(lines[start]):
                start += 1
    return None if start is None else "\n".join(lines[start:]).strip("\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    version = sys.argv[1]
    with open("CHANGELOG.md", encoding="utf-8") as f:
        notes = release_notes(f.read(), version)
    if not notes:
        sys.exit(
            f"CHANGELOG.md has no entries for v{version}. Build the change log "
            "and merge it before tagging the release."
        )
    print(notes)
