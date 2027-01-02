# AGENTS.md

Thin repository adapter for the software factory. Shared rules live in `robodreamer/factory-core`; read its `AGENTS.md`, `review/checklist.md`, `review/risk-tiers.md` and `review/evidence-bundle.md` first. Project-page and simulation-quality harness notes stay in `CLAUDE.md`.

## Core

- **Core version pin:** `factory-core` v0.5.0 (synced from commit `85ab0ab53e69719cfff0734f1cb43318bbaac0a8`). Update the pin deliberately, in its own PR, in all three caller workflows and here.
- **Core location:** `robodreamer/factory-core` on GitHub, read through the pinned reusable workflows above.

## Commit identity

Every commit must use an approved identity for both the author and the committer.

```text
allowed_commit_emails: andypark.purdue@gmail.com
```

CI reads the `ALLOWED_COMMIT_EMAILS` repository variable (comma separated); keep it equal to the list above.

## PR gates (live in CI)

| Check | Workflow | Enforces |
| --- | --- | --- |
| `evidence-bundle` | `.github/workflows/evidence-bundle.yml` | PR body has the six Evidence Bundle sections, filled out |
| `shadow-review` | `.github/workflows/shadow-review.yml` | A structured shadow review comment with an approving verdict |
| `commit-identity` | `.github/workflows/commit-identity.yml` | Author and committer emails are on `ALLOWED_COMMIT_EMAILS` |

After posting the shadow review comment, re-run the `shadow-review` check or edit the PR body. Human sign-off still decides every merge; workflow changes are Always-human risk tier (see "Merging and risk").

## Factory intake

Work enters as an issue labeled `factory`, using `.github/ISSUE_TEMPLATE/factory.yml` (unchanged copy of the core template). See `intake.md` in `factory-core`. PRs use `.github/pull_request_template.md` (copy of the core adapter template at v0.5.0).
- A PR opened by another bot or agent enters at Station 3 through the "Inbound handoff" section of the core's `prompts/run-idea.md`: the receiving agent re-runs the gates (including the local-only gates in the CI parity table) instead of copying results, backfills a 6/6 Evidence Bundle and posts the shadow review before any merge.

## Quick commands

```bash
pixi run pytest -q --timeout=120
pixi run compile-examples
pixi run smoke-examples
pixi run mkdocs build --strict
pixi run validate-release
```

This repository has no `verify-agent` task. The commands above are the CI set; the local-only gates are in the next section.

## CI parity

A green CI run proves only the gates that run in CI. Every gate this repository runs, in CI or not, is listed here.

| Gate | Command | Runs locally | Runs in CI | Why local-only |
| --- | --- | --- | --- | --- |
| Unit tests (default environment) | `pixi run pytest -q --timeout=120` | yes | yes | n/a |
| Examples compile | `pixi run compile-examples` | yes | yes | n/a |
| Examples CPU smoke | `pixi run smoke-examples` | yes | yes | n/a |
| Strict docs build | `pixi run mkdocs build --strict` | yes | yes | n/a |
| Release metadata | `pixi run validate-release` | yes | yes | n/a |
| Distribution build and check | `pixi run python -m build` then `pixi run python -m twine check dist/*` | yes | yes | n/a |
| Lint | `pixi run lint` (`ruff check src/ tests/`) | yes | no | No lint job in the PR workflow, and main does not pass it today, so a CI job would fail until the existing violations are cleaned up |
| Format check | `pixi run ruff format --check src/ tests/` | yes | no | Same as lint: no CI job, and main does not pass it today |
| Type check | `pixi run typecheck` (`mypy src/dhb_xr`) | yes | no | Same as lint: no CI job, and main does not pass it today |
| Pre-commit hooks | `pixi run pre-commit run --files <changed files>` | yes | no | Hooks run on a developer machine at commit time; no CI job (the ruff hooks overlap the lint and format rows) |
| FATROP and rockit tests | `pixi run -e full test-fatrop` (`pytest` with `--timeout=120`) | yes | no | Needs the `full` or `fatrop` environment (CasADi with libfatrop, rockit); CI installs only the default environment. A job on that environment would move it to CI. CasADi is pinned `<3.8` because 3.8.2 can fail or hang |
| C++ extension tests | `pixi run build-cpp` then `pixi run pytest tests/test_cpp.py` | yes | no | Skipped in CI because the extension is not built there; needs a CMake toolchain. A build step in CI would move it |
| GPU and CUDA backends | `pixi run -e cuda pytest tests/` | yes | no | Needs an NVIDIA GPU, which hosted runners do not have; run on a GPU machine before changing those backends |

- Post-merge workflows are not PR gates: `docs.yml` (Pages deploy on push to main), `release.yml` (tag and dispatch when `pyproject.toml` changes on main) and `publish.yml` (on tags).
- Every PR reports a result line in `Gates run` for each local-only gate: the command and its result, or `not run` with the reason. A local-only gate without a result line is a gap that the shadow review flags.
- Keep the table current in the same PR that adds, removes or moves a gate.

## Merging and risk

- Delegated merge follows the core `AGENTS.md`: an agent merges only with the owner's explicit approval of that specific PR, recorded on the PR, with the same head, green CI, a 6/6 Evidence Bundle and an approving shadow review, and the merge must keep the allowlisted author and committer identity. Without that approval, the owner merges.
- Always-human here, in addition to the core list (round the tier up when unsure): anything under `.github/`, the core pin, `ALLOWED_COMMIT_EMAILS` or branch protection, release and publish tooling (`release.yml`, `publish.yml`, `scripts/upload_*.sh`, `scripts/setup_pypirc.sh`, `scripts/validate_release_metadata.py`, version fields in `pyproject.toml`), credentials, and any change that loosens a gate.

## Definition of done

- [ ] The change matches the approved plan, with no scope creep.
- [ ] Tests added or updated; bug fixes include a regression test.
- [ ] The CI set passes locally and CI is green on the latest commit.
- [ ] Every local-only gate in the CI parity table has a result line in `Gates run`, and the table is current.
- [ ] PR uses the Evidence Bundle template and fills every section (the `evidence-bundle` check passes).
- [ ] A structured shadow review is posted as a PR comment with an approving verdict (the `shadow-review` check passes).
- [ ] Risk tier assigned per the core's `review/risk-tiers.md`, rounded up when unsure.
- [ ] Commit author and committer emails are on `allowed_commit_emails`.
- [ ] No local paths, credentials, private integration details or company-specific notes committed.
