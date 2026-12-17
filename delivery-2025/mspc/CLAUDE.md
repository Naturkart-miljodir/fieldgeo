# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Core Commands

### Development Environment

- **Setup**: `uv sync` - Install dependencies and create virtual environment
- **Run CLI**: `uv run mspc <command>` - Execute the CLI tool
- **Run Tests**: `uv run pytest --cov` - Run test suite with coverage
- **Run Single Test**: `uv run pytest tests/test_<module>.py::test_<function>`
- **Type Check**: `uv run mypy mspc/` - Static type checking
- **Lint**: `uv run ruff check --fix` - Code linting with auto-fix
- **Format**: `uv run ruff format` - Code formatting
- **Pre-commit**: `pre-commit run --all-files` - Run all quality checks

### Task Completion Requirements

A task is complete when:

1. Code changes are implemented
1. Tests pass: `uv run pytest --cov`
1. Pre-commit passes: `pre-commit run --all-files`

## Architecture Overview

### Core Components

**CLI Interface** (`cli.py`):

- Click-based command structure with 8 commands: login, info, query, download, status, search, metadata, discover
- Global options: --logfile, --loglevel, --endpoint
- All commands use loguru for logging (never click.echo)

**Provider System** (`providers/`):

- Abstract base class `StacProvider` defines authentication interface
- `PlanetaryComputerProvider`: Microsoft Planetary Computer with SAS token signing
- `GenericProvider`: Generic STAC APIs without authentication
- Automatic provider detection based on endpoint URL

**Core Modules**:

- `client.py`: STAC API client wrapper around pystac-client
- `search.py`: Dataset discovery and catalog navigation
- `query.py`: Spatial/temporal data querying
- `download.py`: Parallel file downloads with smart resume
- `catalog.py`: STAC catalog traversal and collection detection
- `utils.py`: Shared utilities including logging setup

**Data Flow**:

```
CLI Command → Client (with Provider) → STAC API → Provider.sign_items() → Download/Process
```

### Key Design Patterns

**Provider Pattern**: Each STAC endpoint gets a provider class for authentication/signing
**Plugin Architecture**: Endpoint aliases allow custom STAC endpoints via `endpoint_aliases.py`
**Smart Resume**: Downloads verify partial files and resume intelligently
**Emoji Indicators**: Visual indicators for collection types and availability in discovery commands

### Dependencies

**Core**: pystac-client, planetary-computer, geopandas, click, loguru, httpx
**Data Processing**: rasterio, xarray, odc-stac, zarr
**Development**: pytest, pytest-cov, ruff, mypy, pre-commit

### Testing Structure

Tests are organized by module with `test_<module>.py` naming:

- `conftest.py`: Pytest fixtures and configuration
- Integration tests in `tests/integration/`
- All tests use pytest fixtures for mocking STAC APIs
- Test coverage required for task completion

### File Naming Convention

Downloaded files use pattern: `{collection}_{date}_{location}_{item_id}_{asset}.tif`

### Error Handling

Custom exceptions in `exceptions.py`:

- `MspcConnectionError`: Network/API connectivity issues
- `MspcQueryError`: Query parameter or result issues
- `MspcDownloadError`: File download problems
