# Releasing

A release is a tag push: `publish.yml` builds the sdist and wheel, checks the
metadata, installs the wheel into a fresh environment and exercises it, creates
the GitHub release, downloads the assets back and installs *those*, and only
then uploads through PyPI trusted publishing. PyPI refuses a second upload of
the same version, so the version number is the one thing that cannot be fixed
after the fact — the checks below exist to make sure it is right the first time.

## 1. Decide the version

Semantic versioning against the last tag:

```bash
git describe --tags --abbrev=0
```

Breaking change to a documented behaviour (an operator that used to accept a
layout and no longer does, a renamed entry point) → major. New kernels,
operators, or capabilities → minor. Fixes only → patch.

## 2. Update the three places that carry the version

- `pyproject.toml` → `version`
- `CHANGELOG.md` → add `## [X.Y.Z]` above the previous release, move the
  Unreleased entries into it, keep the two link definitions at the bottom
- `README.md` → the compatibility table's `tensorplay-npu` row

`tools/check_release.py` fails if any of the three disagrees.

## 3. Run the device gate

The hosted lanes only check structure; the numeric lanes need a card.

```bash
tools/build_ascendc.sh --check      # fused kernels actually loaded
tools/device_acceptance.sh --bench 60
```

Attach `device-acceptance/report-*.md` to the release notes, or to the pull
request that prepares the release. A release without that report is a release
whose numbers nobody measured.

## 4. Tag and push

```bash
tools/check_release.py --tag vX.Y.Z
git tag -a vX.Y.Z -m "tensorplay-npu X.Y.Z"
git push origin vX.Y.Z
```

The tag name is the version with a `v`; the workflow takes the version from
`pyproject.toml`, so a mismatch is caught by the check above rather than by an
unrepairable PyPI upload.

## 5. Watch the two jobs

- `build` — sdist and wheel, `twine check`, a fresh venv that installs the
  wheel and runs the suite against it.
- `release` — GitHub release with the artifacts, a download of those assets
  back, an install from the release, and the PyPI upload through trusted
  publishing (environment `pypi`, `id-token: write`).

`workflow_dispatch` runs the build only, which is the way to check that a
version can be built before committing to it.

## 6. After publishing

- confirm the PyPI page shows the new version and the wheel for `py3-none-any`;
- confirm the GitHub release has the sdist and the wheel attached and is not a
  draft;
- start the next cycle by adding an empty `## [Unreleased]` section if the
  changelog does not have one.

## When a release is broken

The version is burned, so the repair is a new patch version — not a re-tag.
Yank the bad release on PyPI, leave the GitHub release in place with a note
that points at the fixed version, and record what went wrong in `CHANGELOG.md`.
