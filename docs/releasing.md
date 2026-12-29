# Release process

Hanai develops each minor version on its own branch:

- **`release/vX.Y`** (for example `release/v0.2`) is where that version is built. Every
  change reaches it through a pull request, with tests and a line under **Unreleased**
  in `CHANGELOG.md`. The package version is `X.Y.0.dev0` until the release.
- **`master`** receives each release as a single squashed commit. It is the default
  branch and the one that deploys these docs to GitHub Pages.

(branch-names)=
## Branches for your changes

Work on a short-lived branch named after the change, and delete it once it is merged:

| Branch                   | Use it for                    | Start from, and open the pull request into |
|--------------------------|-------------------------------|--------------------------------------------|
| `feature/<feature_name>` | New functionality             | the open `release/vX.Y` branch             |
| `hotfix/<hotfix_name>`   | Fixes to the released version | `master`                                   |

Other changes follow the same pattern, such as `docs/<topic>`. If no `release/vX.Y`
branch is open, start from `master`. For example:

```bash
git checkout release/vX.Y              # the open version branch
git checkout -b feature/my-encoder
```

## Making a release

1. On `release/vX.Y`, check that the version's "done when" gate in the {doc}`roadmap` passes.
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
     example on a small subset;
   - publishes to [PyPI](https://pypi.org/project/hanai/), but only if the tagged
     commit is on `master` and the tag is a final version (`vX.Y.Z`, no `a`, `b`, `rc`
     or `dev` suffix), and only after the TestPyPI check passed.
5. From Beta v0.1, a release goes to PyPI: squash-merge `release/vX.Y` into `master`,
   then tag that commit on `master` and push the tag. A tag on the version branch stops
   at TestPyPI, which is how to try a release candidate (`v0.3.0rc1`).

Patch fixes (`vX.Y.Z`) go to `master` as their own squashed pull request, and are merged
into the open version branch afterwards.

## One-time setup: trusted publishing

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

For PyPI, do the same on <https://pypi.org/manage/account/publishing/> with the
environment name `pypi`, and create a `pypi` environment in GitHub. Adding yourself as
a required reviewer on the `pypi` environment makes every PyPI upload wait for one
click of approval.

## Building locally

```bash
pip install -e ".[dev]"
python -m build                # dist/hanai-<version>.tar.gz and .whl
twine check --strict dist/*
```
