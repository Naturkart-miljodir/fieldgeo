"""Main CLI entry point for CDSE Download tool.

This module provides the main command-line interface using Click framework,
with global options for configuration, logging, and subcommand registration.
"""

import sys
from pathlib import Path

import click
from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.config import get_config_manager
from cdse_download.exceptions import CDSEError

# Configure default logging to INFO level to prevent DEBUG messages at import time
logger.remove()  # Remove default handler
logger.add(sys.stderr, level="INFO")  # Add INFO-level handler


def setup_logging(logfile: Path | None, loglevel: str) -> None:
    """Configure loguru logging with file and level options."""
    # Remove default logger
    logger.remove()

    # Add console logger with specified level
    logger.add(
        sys.stderr,
        level=loglevel.upper(),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True,
    )

    # Add file logger if specified
    if logfile:
        logger.add(
            logfile,
            level=loglevel.upper(),
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="10 days",
            compression="gz",
        )


# Function moved to utils.cli_helpers to avoid circular imports


@click.group(name="cdse")
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, path_type=Path),
    help="Path to configuration file",
)
@click.option(
    "--logfile",
    type=click.Path(path_type=Path),
    help="Path to log file (default: stderr only)",
)
@click.option(
    "--loglevel",
    type=click.Choice(
        ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], case_sensitive=False
    ),
    default="INFO",
    help="Set logging level",
)
@click.option(
    "--username",
    "-u",
    help="Authentication username (overrides environment variables and .env file)",
)
@click.option(
    "--password",
    "-p",
    help="Authentication password (overrides environment variables and .env file)",
)
@click.pass_context
def main(
    ctx: click.Context, 
    config: Path | None, 
    logfile: Path | None, 
    loglevel: str,
    username: str | None,
    password: str | None,
) -> None:
    """Copernicus Data Space Ecosystem (CDSE) Download Tool.

    A comprehensive tool for searching, downloading, and converting data from
    the Copernicus Data Space Ecosystem. Supports multiple satellite missions
    including Sentinel-1, Sentinel-2, Sentinel-3, Sentinel-5P, Sentinel-6,
    Landsat, and various thematic products.

    Use --help with any subcommand to get detailed usage information.
    """
    # Setup logging first
    setup_logging(logfile, loglevel)

    # Ensure context object exists
    ctx.ensure_object(dict)

    # Store global options in context
    ctx.obj["config_path"] = config
    ctx.obj["logfile"] = logfile
    ctx.obj["loglevel"] = loglevel
    ctx.obj["username"] = username
    ctx.obj["password"] = password

    try:
        # Initialize configuration manager
        config_manager = get_config_manager()

        # Load configuration with optional override
        if config:
            logger.info(f"Loading configuration from: {config}")
            ctx.obj["config"] = config_manager.load_config_file(config)
        else:
            ctx.obj["config"] = config_manager.load()

        # Store config manager for subcommands
        ctx.obj["config_manager"] = config_manager

        logger.debug("CLI initialization complete")

    except CDSEError as e:
        logger.error(f"Configuration error: {e}")
        click.echo(f"Error: {e}", err=True)
        ctx.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error during initialization: {e}")
        click.echo(f"Unexpected error: {e}", err=True)
        ctx.exit(1)


@main.command()
@click.pass_context
def version(ctx: click.Context) -> None:
    """Show version information."""
    try:
        # Try to get version from package metadata
        from importlib.metadata import version as get_version

        version_str = get_version("cdse-download")
        click.echo(f"CDSE Download Tool v{version_str}")

    except Exception:
        # Fallback if package metadata not available
        click.echo("CDSE Download Tool (development version)")


@main.command()
@click.pass_context
def config_info(ctx: click.Context) -> None:
    """Show current configuration information."""
    try:
        from cdse_download.config.loaders import get_config_sources

        config = ctx.obj["config"]

        click.echo("Configuration Information")
        click.echo("=" * 50)

        # Show possible config sources
        config_sources = get_config_sources()
        existing_sources = [str(path) for path in config_sources if path.exists()]
        if existing_sources:
            click.echo(f"Existing config files: {', '.join(existing_sources)}")
        else:
            click.echo("No existing config files found")

        if ctx.obj["config_path"]:
            click.echo(f"Explicit config file: {ctx.obj['config_path']}")

        click.echo(f"Cache enabled: {config.cache.enabled}")
        click.echo(f"Cache directory: {config.cache.cache_dir}")
        click.echo(f"Download directory: {config.storage.base_path}")
        click.echo(f"Log level: {ctx.obj['loglevel']}")

        if ctx.obj["logfile"]:
            click.echo(f"Log file: {ctx.obj['logfile']}")

    except Exception as e:
        logger.error(f"Failed to show configuration: {e}")
        click.echo(f"Error: {e}", err=True)
        ctx.exit(1)


# Import and register command groups
def register_commands() -> None:
    """Register all CLI command groups."""
    try:
        # Import cache commands
        from cdse_download.cache.cli import cache_cli

        main.add_command(cache_cli)

    except ImportError as e:
        logger.warning(f"Failed to import cache commands: {e}")

    try:
        # Import auth commands
        from cdse_download.auth_cli import auth_cli

        main.add_command(auth_cli)

    except ImportError as e:
        logger.warning(f"Failed to import auth commands: {e}")

    try:
        # Import search commands
        from cdse_download.commands.search import search_cli

        main.add_command(search_cli)

    except ImportError as e:
        logger.warning(f"Failed to import search commands: {e}")

    try:
        from cdse_download.commands.download import download_cli

        main.add_command(download_cli)
    except ImportError as e:
        logger.warning(f"Failed to import download commands: {e}")

    try:
        from cdse_download.commands.collections import collections_cli

        main.add_command(collections_cli)
    except ImportError as e:
        logger.warning(f"Failed to import collections commands: {e}")

    try:
        from cdse_download.commands.convert import convert_cli

        main.add_command(convert_cli)
    except ImportError as e:
        logger.warning(f"Failed to import convert commands: {e}")


# Register commands on module import
register_commands()


if __name__ == "__main__":
    main()
