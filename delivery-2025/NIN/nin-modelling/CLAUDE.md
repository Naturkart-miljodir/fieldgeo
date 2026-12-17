# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a NiN (Norwegian Nature Types) modelling project focused on processing and converting between different versions of nature type datasets. The project handles:

- Data processing for NiN datasets (e.g., NiN 2.3 to NiN 3.0 conversions)
- Geospatial data analysis

## Commands

### Development Environment
- `uv sync` - Install dependencies (uses uv as package manager)

### Package Management
- Project uses `uv` as the package manager with `pyproject.toml` configuration
- ALWAYS use `uv` to add new dependencies via `uv add` or to run any type of Python code or script

## Architecture

### Data Processing Pipeline
- **Configuration**: YAML files in `configs/dataset_paths/` define raw and processed dataset locations

### Key Components
- NiN version conversion utilities that parse Excel data into JSON mappings
- Bidirectional conversion dictionaries (NiN 3.0 ↔ NiN 2.3)
- Configuration-driven dataset path management

# Coding practices

- Use the most modern Python syntax, e.g., `X | Y` instead of `Union[X, Y]` for type hinting etc. IMPORTANT!
- When you add new code, make sure it adheres to `isort` logic and `ruff` linting and formatting

## Debugging

- Use `uv add` to add new project dependencies and `uv run` to test code or run helper python scripts!!!
