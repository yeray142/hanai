# Release process

Hanai uses two long-lived branches:

- **`dev`** is where development happens. Every change reaches it through a pull
  request, with tests and a line under **Unreleased** in `CHANGELOG.md`.
- **`master`** only receives `dev` at a release, starting with Beta v0.1, the first
  version with stable basics. It is the default branch and the one that deploys these
  docs to GitHub Pages.

## Making a release

1. On `dev`, check that the version's "done when" gate in the {doc}`roadmap` passes.
2. Bump `version` in `pyproject.toml`, and rename the changelog's **Unreleased**
   section to the new version with its date.
3. Tag the release commit and push the tag:

   ```bash
   git tag -a v0.0.2 -m "Hanai 0.0.2"
   git push origin v0.0.2
   ```

   Release candidates use tags such as `v0.2.0rc1`.
4. The tag starts `.github/workflows/release.yml`, which:
   - checks that the tag matches the version in `pyproject.toml`;
   - builds the sdist and wheel and runs `twine check`;
   - uploads them to [TestPyPI](https://test.pypi.org/project/hanai/);
   - installs `hanai` from TestPyPI in a clean environment and runs the quanvolution
     example on a small subset.
5. From Beta v0.1: merge `dev` into `master`, tag `vX.Y.0` there, and publish to PyPI
   (a PyPI publishing job will be added to the release workflow for v0.1).

Patch fixes (`vX.Y.Z`) go to `dev` first, then to `master` with the next tag.

## One-time setup: TestPyPI trusted publishing

The workflow uploads with [trusted publishing](https://docs.pypi.org/trusted-publishers/),
so no API token is stored in the repository. Before the first tag, the maintainer
registers a pending publisher on TestPyPI
(<https://test.pypi.org/manage/account/publishing/>) with:

| Field             | Value         |
|-------------------|---------------|
| PyPI project name | `hanai`       |
| Owner             | `yeray142`    |
| Repository        | `hanai`       |
| Workflow name     | `release.yml` |
| Environment name  | `testpypi`    |

and creates a `testpypi` environment in the GitHub repository settings
(Settings, Environments).

## Building locally

```bash
pip install -e ".[dev]"
python -m build                # dist/hanai-<version>.tar.gz and .whl
twine check --strict dist/*
```
