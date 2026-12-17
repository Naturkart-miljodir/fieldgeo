"""Cache management CLI commands and utilities."""

import json

import click
from loguru import logger

from cdse_download.config import get_config_manager

from .manager import CacheManager


def format_size(size_bytes: int) -> str:
    """Format size in bytes to human readable format."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


@click.group(name="cache")
def cache_cli():
    """Cache management commands."""


@cache_cli.command()
@click.option(
    "--category",
    "-c",
    help="Cache category to show stats for (odata, stac, collections, general)",
)
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
def stats(category: str | None, output_json: bool) -> None:
    """Show cache statistics."""
    try:
        config_manager = get_config_manager()
        config = config_manager.load()
        cache_manager = CacheManager(config.cache)

        stats_data = cache_manager.get_stats()

        if output_json:
            click.echo(json.dumps(stats_data, indent=2, default=str))
            return

        # Format human-readable output
        click.echo("Cache Statistics")
        click.echo("=" * 50)

        if not stats_data.get("enabled", False):
            click.echo("Cache is disabled")
            return

        # Overall stats
        requests = stats_data["requests"]
        operations = stats_data["operations"]
        storage = stats_data["storage"]
        config_info = stats_data["config"]

        click.echo(f"Hit Rate: {stats_data['hit_rate']:.1f}%")
        click.echo(f"Total Requests: {requests['total']}")
        click.echo(f"  - Hits: {requests['hits']}")
        click.echo(f"  - Misses: {requests['misses']}")
        click.echo()

        click.echo("Operations:")
        click.echo(f"  - Puts: {operations['puts']}")
        click.echo(f"  - Deletes: {operations['deletes']}")
        click.echo(f"  - Errors: {operations['errors']}")
        click.echo()

        click.echo("Storage:")
        click.echo(f"  - Total Size: {format_size(storage['total_size'])}")
        click.echo(f"  - Total Files: {storage['total_files']}")
        click.echo(f"  - Cache Directory: {config_info['cache_dir']}")
        click.echo(f"  - Max Size: {format_size(config_info['max_size'])}")
        click.echo()

        if storage["categories"]:
            click.echo("Categories:")
            for cat_name, cat_stats in storage["categories"].items():
                click.echo(
                    f"  - {cat_name}: {cat_stats['files']} files, {format_size(cat_stats['size'])}"
                )

        if storage.get("oldest_entry"):
            click.echo(f"Oldest Entry: {storage['oldest_entry']}")
        if storage.get("newest_entry"):
            click.echo(f"Newest Entry: {storage['newest_entry']}")

    except Exception as e:
        logger.error(f"Failed to get cache stats: {e}")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort from None


@cache_cli.command()
@click.option(
    "--category",
    "-c",
    help="Cache category to clear (odata, stac, collections, general)",
)
@click.option("--all", "clear_all", is_flag=True, help="Clear all cache categories")
@click.option("--force", "-f", is_flag=True, help="Skip confirmation prompt")
def clear(category: str | None, clear_all: bool, force: bool) -> None:
    """Clear cache entries."""
    try:
        config_manager = get_config_manager()
        config = config_manager.load()
        cache_manager = CacheManager(config.cache)

        if not cache_manager.get_stats().get("enabled", False):
            click.echo("Cache is disabled")
            return

        if clear_all:
            target = "all cache entries"
        elif category:
            target = f"cache entries in category '{category}'"
        else:
            click.echo("Please specify --category or --all")
            raise click.Abort from None

        # Confirmation prompt
        if not force and not click.confirm(f"Are you sure you want to clear {target}?"):
            click.echo("Cancelled")
            return

        # Clear cache
        if clear_all:
            deleted_count = cache_manager.clear_all()
        else:
            deleted_count = cache_manager.clear_category(category)

        click.echo(f"Cleared {deleted_count} cache entries")

    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort from None


@cache_cli.command()
def cleanup() -> None:
    """Clean up expired cache entries."""
    try:
        config_manager = get_config_manager()
        config = config_manager.load()
        cache_manager = CacheManager(config.cache)

        if not cache_manager.get_stats().get("enabled", False):
            click.echo("Cache is disabled")
            return

        deleted_count = cache_manager.cleanup_expired()
        click.echo(f"Cleaned up {deleted_count} expired cache entries")

    except Exception as e:
        logger.error(f"Failed to cleanup cache: {e}")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort from None


@cache_cli.command()
@click.argument("pattern")
def invalidate(pattern: str) -> None:
    """Invalidate cache entries matching URL pattern."""
    try:
        config_manager = get_config_manager()
        config = config_manager.load()
        cache_manager = CacheManager(config.cache)

        if not cache_manager.get_stats().get("enabled", False):
            click.echo("Cache is disabled")
            return

        deleted_count = cache_manager.invalidate_pattern(pattern)
        click.echo(f"Invalidated {deleted_count} cache entries matching '{pattern}'")

    except Exception as e:
        logger.error(f"Failed to invalidate cache: {e}")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort from None


@cache_cli.command()
def health() -> None:
    """Check cache health."""
    try:
        config_manager = get_config_manager()
        config = config_manager.load()
        cache_manager = CacheManager(config.cache)

        if not cache_manager.get_stats().get("enabled", False):
            click.echo("Cache is disabled")
            return

        is_healthy = cache_manager.is_healthy()

        if is_healthy:
            click.echo("✓ Cache is healthy")
        else:
            click.echo("✗ Cache health check failed", err=True)
            raise click.Abort from None

    except Exception as e:
        logger.error(f"Cache health check failed: {e}")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort from None


@cache_cli.command()
@click.option("--enable/--disable", default=None, help="Enable or disable cache")
@click.option("--ttl", type=int, help="Set default TTL in seconds")
@click.option("--max-size", type=str, help="Set max cache size (e.g., '100MB', '1GB')")
def config(enable: bool | None, ttl: int | None, max_size: str | None) -> None:
    """Configure cache settings."""
    try:
        config_manager = get_config_manager()
        config = config_manager.load()

        changed = False

        if enable is not None:
            config.cache.enabled = enable
            changed = True
            click.echo(f"Cache {'enabled' if enable else 'disabled'}")

        if ttl is not None:
            config.cache.default_ttl = ttl
            changed = True
            click.echo(f"Default TTL set to {ttl} seconds")

        if max_size is not None:
            # Parse size string (e.g., "100MB", "1GB")
            size_bytes = _parse_size_string(max_size)
            config.cache.max_size = size_bytes
            changed = True
            click.echo(f"Max cache size set to {format_size(size_bytes)}")

        if changed:
            # Save configuration
            config_manager._config = config
            click.echo("Configuration updated")
        else:
            # Show current configuration
            click.echo("Current Cache Configuration:")
            click.echo(f"  Enabled: {config.cache.enabled}")
            click.echo(f"  Cache Directory: {config.cache.cache_dir}")
            click.echo(f"  Max Size: {format_size(config.cache.max_size)}")
            click.echo(f"  Default TTL: {config.cache.default_ttl} seconds")
            click.echo(f"  Collection TTL: {config.cache.collection_ttl} seconds")
            click.echo(f"  Product TTL: {config.cache.product_ttl} seconds")

    except Exception as e:
        logger.error(f"Failed to configure cache: {e}")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort from None


def _parse_size_string(size_str: str) -> int:
    """Parse size string like '100MB' to bytes."""
    size_str = size_str.upper().strip()

    size_str = size_str.removesuffix("B")

    multipliers = {
        "K": 1024,
        "M": 1024**2,
        "G": 1024**3,
        "T": 1024**4,
    }

    for suffix, multiplier in multipliers.items():
        if size_str.endswith(suffix):
            return int(float(size_str[:-1]) * multiplier)

    # No suffix, assume bytes
    return int(size_str)


# Utility functions for integration
def get_cache_manager() -> CacheManager:
    """Get configured cache manager instance."""
    config_manager = get_config_manager()
    config = config_manager.load()
    return CacheManager(config.cache)


def create_odata_client_with_cache(**kwargs):
    """Create OData client with cache configuration."""
    from cdse_download.config import get_config_manager
    from cdse_download.core.odata import CDSEODataClient

    config_manager = get_config_manager()
    config = config_manager.load()

    return CDSEODataClient(
        cache_config=config.cache, enable_cache=config.cache.enabled, **kwargs
    )


def create_stac_client_with_cache(**kwargs):
    """Create STAC client with cache configuration."""
    from cdse_download.config import get_config_manager
    from cdse_download.core.stac import CDSESTACClient

    config_manager = get_config_manager()
    config = config_manager.load()

    return CDSESTACClient(
        cache_config=config.cache, enable_cache=config.cache.enabled, **kwargs
    )
