#!/usr/bin/env python3
"""Checks changelog fragments, and a pull request's changelog changes.

Every PR adds its changelog entry as a fragment in changelog.d/ instead of
editing CHANGELOG.md, and a release turns the fragments into CHANGELOG.md with
towncrier (see changelog.d/README.md). This script is the same in every
repository that works this way. What differs, the repository's style, is read
from pyproject.toml:

* ``[tool.towncrier]``: the fragment folder, the changelog file, the sections
  (subfolders) and the types. With an ``issue_format``, fragments are named
  after their pull request (``1447.enh.md``, rendered as ``(#1447)``) or start
  with ``+`` when there is none; without one, any name without dots or
  whitespace.
* ``[tool.changelog-fragments]``, all optional:

  - ``wrap``: the width the template wraps bullets at, ``- TYPE: `` included,
    continuation lines indented by two. Without it, a bullet is one line.
  - ``max-lines``: at most this many lines once rendered.
  - ``max-chars``: at most this many characters, ``- TYPE: `` included.
  - ``forbid``: any of ``"code"`` (backticks), ``"env"`` (environment
    variables) and ``"references"`` (PR and issue references, and ticket keys
    of the projects in ``ticket-keys``).
  - ``ticket-keys``: issue-tracker project keys, e.g. ``["ABC"]`` to forbid
    ``ABC-123`` with ``"references"``.

Every fragment is checked for: its place and name, a known type, no bullet or
type prefix of its own on any line, one paragraph, no trailing period, no
trailing ``(#...)`` (that comes from the name), and the limits above.

Usage:
  check_changelog_fragments.py                 check every fragment
  check_changelog_fragments.py FILE ...        check these files
  check_changelog_fragments.py --pr BASE HEAD [--no-changelog]
      check what HEAD changes against BASE: it must add a fragment and must
      not edit the changelog, unless it is a release (it edits the changelog
      and deletes fragments) or --no-changelog is given; the fragments it adds
      or changes are always checked
"""

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10; tomllib is 3.11+
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        sys.exit("check_changelog_fragments.py needs Python 3.11+, or tomli on 3.10")

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "pyproject.toml", "rb") as f:
    _pyproject = tomllib.load(f)["tool"]
TOWNCRIER = _pyproject["towncrier"]
STYLE = _pyproject.get("changelog-fragments", {})

DIRECTORY = TOWNCRIER.get("directory", "changelog.d")
CHANGELOG = TOWNCRIER.get("filename", "CHANGELOG.md")
SECTIONS = [s["path"] for s in TOWNCRIER.get("section", [])] or [""]
TYPES = {t["directory"]: t["name"] for t in TOWNCRIER["type"]}
NAMED_AFTER_PR = bool(TOWNCRIER.get("issue_format"))

WRAP = STYLE.get("wrap")
MAX_LINES = STYLE.get("max-lines")
MAX_CHARS = STYLE.get("max-chars")
FORBID = set(STYLE.get("forbid", []))
TICKET_KEYS = [re.escape(k) for k in STYLE.get("ticket-keys", [])]
UNKNOWN = FORBID - {"code", "env", "references"}
if UNKNOWN:
    sys.exit(f"pyproject.toml: unknown [tool.changelog-fragments] forbid: {UNKNOWN}")


def _folder(section: str) -> str:
    return f"{DIRECTORY}/{section}" if section else DIRECTORY


# Not fragments: the folder's docs and template, and what keeps the section
# folders in git. By path: a README.md anywhere else is a misplaced fragment.
SCAFFOLDING = {f"{DIRECTORY}/README.md", f"{DIRECTORY}/template.md.j2"} | {
    f"{_folder(s)}/.gitkeep" for s in SECTIONS if s
}

_STEM = r"(?:\d+|\+[^.\s/]+)" if NAMED_AFTER_PR else r"[^.\s/]+"
NAME = re.compile(rf"^(?P<stem>{_STEM})\.(?P<type>[a-z]+)(?:\.\d+)?\.md$")
# Any Markdown list marker, or a type prefix.
PREFIX = re.compile(
    r"^([-*+]\s|\d+[.)]\s|(" + "|".join(sorted(set(TYPES.values()))) + r"):)",
    re.IGNORECASE,
)
TRAILING_REFERENCE = re.compile(r"\(#\d+(?:,\s*#\d+)*\)$")
REFERENCE = re.compile(
    r"(?<![\w&])#\d+\b|\bgh-\d+\b|github\.com/\S+/(pull|issues|commit)/"
    r"|\b(?:PR|pull request|issue)s?\s+#?\d+\b"
    + "".join(rf"|\b{key}-\d+\b" for key in TICKET_KEYS),
    re.IGNORECASE,
)
ENV_VAR = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")


def _naming_rule() -> str:
    folders = " or ".join(f"{_folder(s)}/" for s in SECTIONS)
    stem = "<PR>.<type>.md (or +<name>.<type>.md without a PR)" if NAMED_AFTER_PR \
        else "<name>.<type>.md"  # fmt: skip
    return (
        f"put it in {folders} and name it {stem}, without spaces, with <type> "
        f"one of {', '.join(TYPES)}"
    )


def is_fragment_path(rel: str) -> bool:
    """Whether a path is a fragment's: in a section folder, not scaffolding,
    and named like a fragment of a known type. Used to count the fragments a
    PR adds or deletes, so that neither adding nor deleting another file
    (a misplaced README, say) counts; problems() reports misnamed files."""
    parent, _, name = rel.rpartition("/")
    match = NAME.match(name)
    return (
        rel not in SCAFFOLDING
        and parent in {_folder(s) for s in SECTIONS}
        and match is not None
        and match["type"] in TYPES
    )


def rendered(prefix: str, text: str) -> list[str]:
    """The bullet's lines as the template renders them: `- ` followed by
    `TYPE: text` through Jinja's wordwrap filter at WRAP - 2 columns, with
    continuation lines indented by two (the filter is textwrap underneath)."""
    if WRAP is None:
        return [f"{prefix}{text}"]
    lines = textwrap.wrap(
        f"{prefix[2:]}{text}",
        WRAP - 2,
        expand_tabs=False,
        replace_whitespace=False,
        break_long_words=False,
    )
    return [f"- {lines[0]}"] + [f"  {line}" for line in lines[1:]]


def problems(rel: str) -> list[str]:
    parent, _, name = rel.rpartition("/")
    match = NAME.match(name)
    if (
        parent not in {_folder(s) for s in SECTIONS}
        or not match
        or match["type"] not in TYPES
    ):
        return [f"{rel}: {_naming_rule()}"]
    prefix = f"- {TYPES[match['type']]}: "

    # A symlink would be checked as whatever it points to, e.g. the README.
    if (ROOT / rel).is_symlink():
        return [f"{rel}: a fragment is a file of its own, not a symlink"]
    raw = (ROOT / rel).read_text(encoding="utf-8").strip()
    if not raw:
        return [f"{rel}: is empty"]
    found = []
    if any(PREFIX.match(line.strip()) for line in raw.splitlines()):
        found.append(
            f"{rel}: no bullet or type prefix; one fragment is one bullet, and its "
            "prefix comes from the file name"
        )
    if re.search(r"\n\s*\n", raw):
        found.append(f"{rel}: one bullet is one paragraph")
    # The template joins the lines and rewraps them.
    text = " ".join(line.strip() for line in raw.splitlines() if line.strip())
    if WRAP is None and "\n" in raw:
        found.append(f"{rel}: write the bullet on one line; it is not wrapped")
    # What the template appends after the text, e.g. " (#1447)" for a fragment
    # named after its PR; it counts towards the length limits. Without an
    # issue_format nothing is appended, whatever the name. The other checks
    # look at the fragment's own text.
    suffix = (
        f" (#{match['stem']})" if NAMED_AFTER_PR and match["stem"].isdigit() else ""
    )
    lines = rendered(prefix, text + suffix)
    if MAX_LINES is not None and len(lines) > MAX_LINES:
        found.append(
            f"{rel}: {len(lines)} lines once rendered at {WRAP} columns; "
            f"keep it to {MAX_LINES}"
        )
    length = len(prefix) + len(text) + len(suffix)
    if MAX_CHARS is not None and length > MAX_CHARS:
        found.append(
            f"{rel}: {length} characters with '{prefix}'"
            + (f" and '{suffix.strip()}'" if suffix else "")
            + "; "
            f"keep it to about {MAX_CHARS}"
        )
    if text.endswith("."):
        found.append(f"{rel}: no trailing period")
    if TRAILING_REFERENCE.search(text):
        found.append(
            f"{rel}: leave out the trailing (#...)"
            + ("; name the file after the PR instead" if NAMED_AFTER_PR else "")
        )
    elif "references" in FORBID and REFERENCE.search(text):
        found.append(f"{rel}: no PR, issue or ticket references")
    if "code" in FORBID and "`" in text:
        found.append(f"{rel}: no code names; say what changed for the user")
    if "env" in FORBID and ENV_VAR.search(text):
        found.append(f"{rel}: no environment variables; say what changed for the user")
    return found


def check(paths: list[str]) -> int:
    paths = [p for p in paths if p not in SCAFFOLDING]
    errors = [e for p in paths for e in problems(p)]
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        return 1
    print(f"{len(paths)} changelog fragment(s) valid.")
    return 0


def changed(base: str, head: str, status: str, *paths: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "-z", "--name-only", f"--diff-filter={status}", base, head,
         "--", *paths],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return [p for p in out.split("\0") if p]


def check_pr(base: str, head: str, no_changelog: bool) -> int:
    status = 0
    if not no_changelog:
        added = [p for p in changed(base, head, "A", DIRECTORY) if is_fragment_path(p)]
        deleted = [
            p for p in changed(base, head, "D", DIRECTORY) if is_fragment_path(p)
        ]
        edits_changelog = bool(changed(base, head, "AMDRT", CHANGELOG))
        if edits_changelog and deleted:
            print(f"A release: {CHANGELOG} is built from the fragments it deletes.")
        elif edits_changelog:
            print(
                f"::error::Don't edit {CHANGELOG} directly; add a fragment in "
                f"{DIRECTORY}/ (see {DIRECTORY}/README.md). It is added to "
                f"{CHANGELOG} at the next release.",
                file=sys.stderr,
            )
            status = 1
        elif not added:
            print(
                f"::error::Add a changelog fragment in {DIRECTORY}/ (see "
                f"{DIRECTORY}/README.md), or label the PR no-changelog.",
                file=sys.stderr,
            )
            status = 1
        else:
            print("Fragment(s): " + ", ".join(added))
    # Always, label or not, and only what this PR adds or changes, so a PR is
    # never failed for someone else's fragment.
    # T: a type change, e.g. a fragment replaced by a symlink.
    touched = changed(base, head, "AMRT", DIRECTORY)
    return check(touched) or status


def main(argv: list[str]) -> int:
    if argv[:1] == ["--pr"]:
        if len(argv) not in (3, 4) or argv[3:] not in ([], ["--no-changelog"]):
            sys.exit(__doc__)
        return check_pr(argv[1], argv[2], no_changelog=len(argv) == 4)
    if argv:
        # Not resolve(): that follows symlinks, and a fragment symlinked to the
        # README would pass as the README.
        paths = [
            Path(os.path.relpath(os.path.abspath(a), ROOT)).as_posix() for a in argv
        ]
    else:
        paths = sorted(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / DIRECTORY).rglob("*")
            if p.is_file()
        )
    return check(paths)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
