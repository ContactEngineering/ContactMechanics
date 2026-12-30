# Changelog fragments

Every PR adds its changelog entry here, as a file of its own, instead of editing
[CHANGELOG.md](../CHANGELOG.md). At release, [towncrier](https://towncrier.readthedocs.io)
turns the files into the new version's section of `CHANGELOG.md` and deletes them.
No two PRs edit the same file, so open PRs no longer conflict over the changelog.

## Writing one

One file per change, directly in this folder:

```
changelog.d/<name>.<type>.md
```

- **`<name>`** is anything unique without dots, slashes or spaces; your branch
  name, with `/` and `.` replaced by `-`, is the easiest. A second change of the same type on the
  branch is `<name>.<type>.1.md`.
- **`<type>`** is the bullet's prefix, in lowercase: `api` (interface change),
  `enh` (new feature), `bug` (fix), `perf` (speed or memory), `sec` (security),
  `build`, `maint`, `tst`, `doc`, `ci`. A release lists them in this order.
- **The text is the bullet without `- ENH: `**, which comes from the file name.
  Write it on one line or several; it is wrapped at 92 columns when rendered.

```sh
printf 'Dual solver reports its progress to a logger\n' \
    > changelog.d/lp-dual-logging.enh.md
```

## Style

Keep to these so entries stay uniform. The fragment check enforces the ones
marked (checked).

- One bullet per user-visible change, at most two lines when rendered (about 200
  characters including its prefix, checked). No bullet or prefix of your own
  (checked).
- Say what changed for the user and, if useful, why or by how much.
- Name only public API (functions, classes, arguments), and only where needed,
  e.g. for an `API:` change; no internal names or source files, no environment
  variables (checked).
- No commit, PR or issue references (checked).
- No trailing period (checked).
- Small related fixes may share one bullet.

A PR with nothing a user would notice (a refactoring, a test-only change, a fix
to an old entry) takes the `no-changelog` label instead.

## Previewing

```sh
uvx towncrier build --draft --version 1.9.0
python .github/check_changelog_fragments.py
```

The first prints the section the fragments would make, without changing anything.
The second checks the fragments against the style (with file arguments, just
those).

## Releasing

On a release branch off `main`:

```sh
uvx towncrier build --yes --version 1.9.0 --date "$(LC_ALL=C date -u +%d%b%y)"
```

That writes the `v1.9.0 (DDMonYY)` section at the top of `CHANGELOG.md` and
`git rm`s the fragments. Commit, open the release PR, and tag the merge commit
`1.9.0`: the package takes its version from the tag.

Pushing the tag publishes the package on PyPI (`.github/workflows/publish.yml`, as
the trusted publisher with the environment `pypi`) and creates the
[release page](../../../releases) on GitHub, titled `v1.9.0`, with that section as
its notes (the `Release` workflow, `.github/workflows/release.yml`, and
`.github/release_notes.py`). The workflow fails if `CHANGELOG.md` at the tag has no
section for the version, so tag only after the release PR is merged. Check that the
page is there.

## Checks

The `Changelog fragment` check fails a PR into `main` that adds no fragment or
edits `CHANGELOG.md` directly. A release PR, which edits `CHANGELOG.md` and
deletes fragments, passes. The `no-changelog` label lifts both rules, but the
fragments a PR adds or changes are always checked against the style.

The layout is set in `[tool.towncrier]` in `pyproject.toml`, the heading and
bullets in [template.md.j2](template.md.j2), and the style the check enforces in
`[tool.changelog-fragments]`. The check itself,
`.github/check_changelog_fragments.py`, and the workflow that runs it,
`.github/workflows/changelog.yml`, are the same in every repository that keeps
its changelog this way; change them in all of them together.
