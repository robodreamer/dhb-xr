# AGENTS.md

Thin repository adapter for the software factory. Shared rules live in `robodreamer/factory-core`; read its `AGENTS.md`, `review/checklist.md`, `review/risk-tiers.md` and `review/evidence-bundle.md` first. Project-page and simulation-quality harness notes stay in `CLAUDE.md`.

## Core

- **Core version pin:** `factory-core` at commit `5cc9d99` (`5cc9d99927a1a15b05d88104b599fdfb4f6403f7`). Update the pin deliberately, in its own PR, in all three caller workflows and here.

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

After posting the shadow review comment, re-run the `shadow-review` check or edit the PR body. Human sign-off still decides every merge; workflow changes are Always-human risk tier.

## Factory intake

Work enters as an issue labeled `factory`, using `.github/ISSUE_TEMPLATE/factory.yml` (unchanged copy of the core template). See `intake.md` in `factory-core`.

## Quick commands

```bash
pixi run pytest -q
pixi run mkdocs build --strict
pixi run validate-release
```
