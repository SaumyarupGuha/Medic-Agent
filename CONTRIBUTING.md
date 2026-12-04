# Contributing

## Setup

```bash
cd Code
pip install -r requirements.txt
cp .env.example .env      # add GEMINI_API_KEY (only needed for live LLM generation)
python -m pytest tests -q # hermetic: no network, no models, no API calls
```

## Branches and commits

- Work on a feature branch (`feat/...`, `fix/...`) and merge into `main` once tests pass.
- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat(...)`, `fix(...)`, `test(...)`, `docs(...)`,
  `refactor(...)`, `chore(...)`. Keep each commit to one logical change.
- Check `git status` before committing so scratch files are not staged.

## Results

Every number in `README.md` and `Code/results/RESULTS.md` comes from `python run_all.py`. Never edit results by hand; re-run
the script and commit the regenerated files together with the code change that produced them.

## Secrets and generated files

- Never commit `.env`, API keys or tokens. Configuration goes in `Code/.env.example` as placeholders.
- Keep caches and build output out of git: `__pycache__/`, `.pytest_cache/`, embedding caches in `Code/data/cache/`,
  Streamlit caches. Update `.gitignore` when a new tool adds new temporary files.
