# Contributing to fast-vollib

Thank you for your interest in contributing! This document outlines the
process for reporting bugs, proposing features, and submitting pull requests.

---

## Reporting issues

Please open a [GitHub issue](https://github.com/raeidsaqur/fast-vollib/issues)
and include:

- A minimal reproducible example
- Your Python version and platform
- The installed versions of `fast-vollib` and relevant extras (`torch`, `jax`)

---

## Development setup

```bash
git clone https://github.com/raeidsaqur/fast-vollib.git
cd fast-vollib

# Install all dev dependencies (requires Python >=3.10 and uv)
uv sync --all-groups

# Run the test suite
uv run pytest tests/ -v

# Optional backends normally skip when absent. Name the ones this run must
# actually exercise and a missing or skipped backend fails instead.
uv sync --all-groups --extra torch --extra jax
FV_REQUIRE_BACKENDS=torch,jax uv run pytest tests/ -q

# Lint and format
uv run ruff check . --fix
uv run ruff format .

# Type-check (must be clean; CI fails on any error)
uv run mypy
```

---

## Pull request guidelines

1. **Open an issue first** for any non-trivial change so we can discuss the
   approach before you invest time implementing it.
2. **Keep PRs focused** — one logical change per pull request.
3. **Add or update tests** for every bug fix and new feature.
4. **Ensure all checks pass** (ruff lint, ruff format, pytest) before
   requesting review.
5. **Update the changelog** (`docs/changelog.md`) under `[Unreleased]`.

---

## Contributing a surface model

Choose the protocol that matches the model's lifecycle. A trained smoother
implements `condition(context, *, rng=None)` and returns a surface with
`evaluate(points, *, market=None)`. That return value is the integration point
for pricing diagnostics, grid materialization and model comparison. An external
implementation can use the public types directly. [Surface model guide](docs/surface_models.md#implementing-a-conditional-surface-estimator)

For neural models, start with the [PyTorch example](examples/neural_iv_surfaces.py).
Implement `TensorIVSurface.evaluate_tensor(query)` when a conditioned surface
can reuse its state for on-device queries. Keep `evaluate(points)` available
for callers that consume host predictions.

The interface lets researchers compare implementations with the same observations and
diagnostics. A developer can implement that interface on Linux x86-64, Linux
Arm64, or macOS using the hardware and numerical backend available there.
Operating system, CPU architecture, accelerator, precision and gradient support
are separate capabilities. State and test each combination you support.

- Preserve canonical coordinates, annualized IV units, query order, IDs and
  validity. Exercise duplicate coordinates with distinct point IDs and a query
  outside the supported domain. Check the conditioned surface still gives the
  same answer after the estimator conditions on another snapshot.
- Test a complete call through the public consumer with the same fixture used
  for another model. Include a fixed numerical reference. Protocol membership
  alone checks method presence.
- Keep training, device placement, tensor precision and optional libraries in
  the implementation. State which paths preserve gradients and where results
  move to the host. For a built-in, declare supported combinations and
  checkpoint requirements in the capability catalog, and test import behavior
  with the optional backend absent.

---

## Code style

- Formatter: `ruff format` (Black-compatible, line length 100)
- Linter: `ruff check` (E/F/I rules; see `ruff.toml` for full config)
- Type hints: encouraged throughout; the package ships `py.typed`

---

## Release procedure

The Git tag identifies the source commit; the GitHub Release supplies the
announcement and downloads for that tag. The `Release` workflow publishes to
PyPI on a pushed `v*` tag, not on publication of a GitHub Release. Hatch VCS
derives the distribution version from the tag: `v0.2.3` produces `0.2.3`.

1. Prepare `release/vX.Y.Z` from up-to-date `main`. Promote the changelog's
   unreleased changes to the planned version and date, update `CITATION.cff`
   and the README release summary, and prepare public release notes. Preserve
   the concept DOI; do not invent a version-specific DOI or edit the generated
   `src/fast_vollib/_version.py`.
2. Run lint, formatting, the type-check baseline, tests, schema and reference
   checks, a strict documentation build, and distribution metadata checks.
   Ordinary untagged builds use a VCS-derived development version. For
   TestPyPI, the workflow reads the release target from `CITATION.cff` and
   appends `.devN`, where N counts first-parent commits on `main` since the
   preceding version tag. The target's own tag is excluded from this count.
3. Submit the release branch for review and merge it into `main`. If publication
   moves to another day, update the release date and affected documentation
   links before merging. Verify CI on the intended merged commit.
4. Create an annotated `vX.Y.Z` tag on that verified commit in `main`, then push
   **only that tag**. Check that the `Release` workflow builds the intended
   version and successfully publishes both distributions to PyPI. A `main`
   push publishes to TestPyPI separately; that is not the stable release.
5. After the PyPI publish job succeeds, the tag workflow creates the GitHub
   Release from the matching section of `docs/changelog.md`. Verify the
   announcement, tag and package links. To recover a missing announcement,
   rerun the failed job or use `gh release create vX.Y.Z --verify-tag` with
   the reviewed notes.

Do not move a published tag to fix a release, and do not use the production
workflow's manual dispatch on an untagged branch. Keep the version, tag target,
and published distributions consistent; fixes after publication need a new
version. Creating the GitHub Release after PyPI succeeds makes the announcement
accurate, but the two publications are not an atomic operation.

---

## License

By contributing, you agree that your contributions will be licensed under the
[Apache License 2.0](LICENSE) that covers this project.
