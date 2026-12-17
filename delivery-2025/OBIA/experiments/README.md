# Experiment Management

This directory contains everything needed for running and comparing
sensitivity analysis experiments.

## Quick Start

The scripts work from any directory (both project root and experiments/):

```bash
# From project root:
uv run python experiments/run_experiments.py --list
uv run python experiments/run_experiments.py --all
uv run python experiments/compare_experiments.py

# Or from experiments/ directory:
uv run python run_experiments.py --list
uv run python run_experiments.py --all
uv run python compare_experiments.py
```

## Files

- **`experiments.yaml`** - Registry of all experiments with their configurations
- **`run_experiments.py`** - Script to run experiments automatically
- **`compare_experiments.py`** - Script to compare results and generate visualizations
- **`EXPERIMENTS.md`** - Comprehensive documentation

## See Also

- Full documentation: [EXPERIMENTS.md](EXPERIMENTS.md)
- Results are saved to: `../results/`
- Comparison outputs: `../results/comparisons/`
