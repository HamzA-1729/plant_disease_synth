# Contributing to `plant_disease_synth`

1. Fork the repository and create a feature branch from `main`.
2. Install dependencies with `uv sync`.
3. Run the test suite and linter before opening a PR:
   ```bash
   uv run pytest -v -m "not slow"
   uv run ruff check src tests
   ```
4. Follow Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
5. Never commit datasets, latent caches (`*.pt`, `*.npy`), model weights, or `.env` files.
