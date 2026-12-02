# Working conventions for this repo

Distilled from recurring feedback across sessions. Follow these when making changes here.

## Branches
- `main` is the release branch and the only working branch; the RO-Crate work (`dev-new-rocrate`) was
  merged into it (PR #11) and that branch deleted.
- Short-lived feature branches are fine, but merge them back into `main` and delete them when done.

## Releases
- Before writing a release body, read the current [shared component release-note guide](https://github.com/NL-BioImaging/NL-BIOMERO/blob/master/.agents/skills/omero-biomero-expert/references/component-release-notes.md). Keep the format there rather than copying it into this repository.
- Release only from `main`, with the next `v0.x.y` tag after the latest release (`gh release list`): a minor
  bump (`v0.6.0` -> `v0.7.0`) for new features or changed defaults, a patch bump for fixes only. Use generated
  notes as input for the concise release body. Publishing the release builds the Docker image
  (`.github/workflows/docker-image.yml`), deploys the docs (`.github/workflows/docs.yml`)
  and publishes the package to PyPI (`.github/workflows/publish.yml`; a manual run publishes to TestPyPI).
- Only release when converter code changed. Test-only (or docs-only) changes need no release: the docs deploy
  to GitHub Pages on any push to `main` that changes `docs/`, `mkdocs.yml` or `src/` (or by hand:
  `gh workflow run docs.yml`).
- The version is taken from the release tag, not from the code: `src/biomero_converter/version.py` uses the
  `BIOMERO_CONVERTER_VERSION` env var (set in the Docker build from the tag) or `git describe --tags`, else the
  installed package version (setuptools-scm, from the tag).
  Don't add a version number anywhere else.
- After a release that fixes a GitHub issue, comment on the issue with the release link.

## Commits
- Commit and push only when asked, and only after the change is validated (tests / round-trip check).
- Small, focused commits with a "why" in the message; link issues (`Fixes #N`).

## Testing
- Test data lives in `C:/Project/slides` (Leica examples in `C:/Project/slides/Leica`).
- `test/test_convert.py`: each `filenames = [...]` line overrides the previous one; the last one is the active
  selection. Add new formats there rather than creating a new test file.
- Tests are about metadata variety: prefer small, varied files, run those first, and skip huge binary image
  examples (MIRAX `.mrxs`, iSyntax take 5-40+ min per format) unless asked.
- Run long test runs in the background, ordered small to large, and report as results come in.
- `test_convert` only compares pixel size (and wells), and only the first output of multi-image files: when
  changing a writer or source, also check the pixel data round-trips (read the output back with `create_source`).

## Sources
- New sources derive from `ImageSource`; follow `TiffSource` for structure (`init_metadata()` fills the
  attributes, getters return them). Register the extension in `src/biomero_converter/helper.py`.
- Leica (`src/biomero_converter/LeicaSource.py`, via `liffile`): follow https://github.com/NL-BioImaging/ConvertLeica-Docker for
  image selection (`image_uuid`) and tile scan stitching.

## Carrying work across sessions
- Record the current task, its plan and how far it got under "In progress" in `notes/todo_known_issues.md`
  before editing code, and keep it updated. Clear it once the task is done.
- On "continue" with no other context, read that section first and resume from it.
