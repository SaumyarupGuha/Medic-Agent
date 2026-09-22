# Git Hygiene & Repository Access Rules

This document defines strict operational guidelines and access boundaries for contributors, automated agents, and developers working within this codebase.

---

## 1. Remote & Online Push Policy

> [!CAUTION]
> **ONLINE GIT PUSH IS STRICTLY PROHIBITED.**
> Under no circumstances may any agent or script push code to GitHub or any external online remote repository.

- **Blocked Pushes**: The remote push target is permanently disabled (`pushurl = DISABLED_DO_NOT_PUSH_ONLINE`) and enforced via `.git/hooks/pre-push`.
- **Local Only**: All git actions (commits, local branching, rebases, stashes) must remain strictly local to this machine.

---

## 2. Directory Access Boundaries

### 📁 `online_repo/` (Untouchable Online Mirror)
- **Status**: Read-only reference clone of the remote GitHub repository.
- **Rule**: **NEVER edit, modify, add, or delete files inside `online_repo/`** unless explicitly commanded by the user in a direct prompt.
- **Tracking**: Ignored by root `.gitignore` to prevent recursive submodule/git conflicts.

### 📁 Root Directory (`Healthcare Project/`)
- **Status**: Primary active development workspace.
- **Rule**: **All source code edits, feature development, bug fixes, testing, and executions must take place here.**

---

## 3. Git Hygiene & Commit Standards

### 🛡️ Secrets & Sensitive Data
- Never commit `.env`, API credentials, tokens, passwords, or personal access tokens.
- Ensure all environment configurations use template files (e.g. `.env.example`).

### 📦 Artifact & Cache Management
- Keep generated caches, build artifacts, temporary model weights, and local databases out of git:
  - Python caches (`__pycache__/`, `*.pyc`, `*.pyo`, `.pytest_cache/`)
  - Intermediate numpy / vector caches (`Code/data/cache/*.npy`, `*.json`)
  - Office and backup scratch files (`*_backup.docx`, `scratch_*`)
  - Streamlit internal caches
- Keep `.gitignore` updated whenever new temporary file formats or tools are introduced.

### 📝 Commit Quality
- Use concise, atomic, and descriptive commit messages following the Conventional Commits specification:
  - `feat(...)`: New features or capabilities
  - `fix(...)`: Bug fixes
  - `test(...)`: Adding or updating test suites
  - `docs(...)`: Documentation and guide updates
  - `refactor(...)`: Code refactoring without behavior change
  - `chore(...)`: Tooling, dependencies, or git configuration
- Always verify `git status` before committing to avoid staging unwanted or scratch files.

---

## 4. Enforcement Checklist

Before concluding any development task or session:
1. [ ] Confirm no online push was attempted or executed.
2. [ ] Confirm `online_repo/` remains completely unmodified.
3. [ ] Verify `git status` to ensure only intended project files were touched.
4. [ ] Verify all automated tests pass without generating untracked residual files.
