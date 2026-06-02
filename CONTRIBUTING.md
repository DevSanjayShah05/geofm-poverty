# Contributing to GeoFM-Poverty

## Development Setup

```bash
git clone https://github.com/YOUR_USERNAME/geofm-poverty.git
cd geofm-poverty
pip install -e ".[dev]"
pre-commit install
```

## Running Tests

```bash
pytest tests/ -v                    # All tests
pytest tests/test_models.py -v     # Model tests only
pytest tests/ -k "TestGeoFM" -v   # Specific class
```

## Code Style

- Formatter: `black` (100 char line length)
- Linter: `ruff`
- Type hints required for all public functions
- Pre-commit hooks enforce style on every commit

## Adding a New Experiment

1. Add a new config file in `configs/`
2. Add a new script in `scripts/`
3. Log all metrics to wandb
4. Add tests in `tests/`
5. Document in the relevant `docs/` file

## Reproducibility Checklist

Before submitting a PR with new results:
- [ ] All random seeds set in config
- [ ] Checkpoint saved and path documented
- [ ] wandb run linked in PR description
- [ ] Results table updated in README
