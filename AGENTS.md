# AGENTS.md

## Project Overview

`anti_tdx` is a Python project for processing Tongdaxin (通达信) stock market data using `pandas` and `pyarrow`.

## Environment & Tooling

- Package & environment manager: `uv` (Python 3.12+, pinned in `.python-version`)
- Linter & formatter: `ruff`
- Test runner: `pytest`
- Source layout: `src/anti_tdx/` and `tests/`

## Common Commands

```bash
# Install / sync dependencies
uv sync

# Run tests
uv run pytest

# Lint and format check
uv run ruff check .
uv run ruff format --check .

# Auto-format code
uv run ruff format .

# Run CLI entry point
uv run anti-tdx
```

## Conventions

- Manage all dependencies via `uv add` / `uv add --dev` and commit `uv.lock`.
- Keep raw Tongdaxin binary files and exported Parquet/CSV datasets under `data/` (ignored by Git).
- Add unit tests under `tests/` for every new parser or data-processing module.
