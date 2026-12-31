# Project Rules & Agent Instructions

## Project Overview
This repository is an autonomous, human-in-the-loop multi-agent AI pipeline designed to automate deep academic literature reviews using **LangGraph**, **FastAPI**, **PostgreSQL + pgvector**, **Redis**, and **React/Next.js**.

---
## Agent Commit Policy
Antigravity **may** create commits (and push branches / open PRs when requested), provided **every** rule in this file is satisfied:
1. **Fork-only target:** Push and open PRs **only** against the `jenil-149` fork (`fork` remote / `-R jenil-149/Multi-Agent-Research-System-Architecture`), never `origin` (`saumyashah0510`).
2. **Branch protection:** Never commit or push directly to `main`; always work on a valid `<type>/<kebab-case-name>` branch (`feature/`, `docs/`, `fix/`, `test/`, `refactor/`, `ci/`).
3. **Gatekeepers required:** `pre-commit run --all-files` (hygiene, Ruff, Black, Bandit, Pytest) — plus frontend `npm run lint`, `tsc --noEmit`, `vitest run`, and `npm run build` when frontend files change — MUST pass before committing.
4. **Commit hygiene:** Use Conventional Commits (`<type>(<scope>): <description>`) and verify no secrets or local environment artifacts (`.env`, `.jwt.key`, `.venv-linux`, `node_modules`) are staged.

## Target Repository Rule (CRITICAL)
- **Work ONLY in the `jenil-149` fork (`https://github.com/jenil-149/Multi-Agent-Research-System-Architecture`, Git remote `fork`).**
- **NEVER push branches or open Pull Requests against the original upstream repository (`saumyashah0510/Multi-Agent-Research-System-Architecture`, Git remote `origin`).**
- Always pass `-R jenil-149/Multi-Agent-Research-System-Architecture` when using `gh pr` commands, and always push to `fork` (not `origin`).

## Strict Repository Protection & Development Rules

### 1. Zero Code Without Infrastructure
- Do NOT create backend application code until repository gatekeepers, CI/CD, and module design blueprints are established.
- Always follow the step-by-step approval workflow.

### 2. Git Branch Naming Conventions
All branches must follow lowercase naming with hyphens:
- `feature/<name>` — New agents or features (e.g., `feature/search-agent-arxiv`)
- `docs/<name>` — Documentation and team guides (e.g., `docs/step-01-langgraph-guide`)
- `fix/<name>` — Bug fixes or test fixes (e.g., `fix/pdf-parsing-memory-leak`)
- `test/<name>` — Test suites (e.g., `test/synthesis-unit-tests`)
- `refactor/<name>` — Code restructures (e.g., `refactor/vector-store-queries`)
- `ci/<name>` — CI/CD workflows or pre-commit config (e.g., `ci/update-bandit-scanner`)

> ❌ **Direct pushes to `main` are strictly forbidden and blocked by GitHub branch protection.**

---

### 3. Automated Gatekeepers (Pre-Commit & CI)
Before any `git commit`, the following checks MUST pass:
- **Code Hygiene**: No trailing whitespace, check YAML/JSON syntax, large files (<1MB), no private keys.
- **Ruff & Black**: Code linting & automatic formatting.
- **Bandit**: Static security vulnerability scanning.
- **Pytest**: All backend unit and integration tests must pass 100%.

---

### 4. Git Contribution Workflow for All Team Members
1. Pull latest `main` from fork: `git checkout main && git pull fork main`
2. Create branch: `git checkout -b feature/<your-feature-name>`
3. Run local checks: `pre-commit run --all-files`
4. Commit: `git commit -m "feat(<scope>): description"`
5. Push to the `jenil-149` fork: `git push -u fork feature/<your-feature-name>`
6. Open Pull Request on the **`jenil-149` fork only** targeting `main`:
   `gh pr create -R jenil-149/Multi-Agent-Research-System-Architecture --base main --head <branch-name> --fill`
   *(Never target `saumyashah0510/Multi-Agent-Research-System-Architecture`.)*
