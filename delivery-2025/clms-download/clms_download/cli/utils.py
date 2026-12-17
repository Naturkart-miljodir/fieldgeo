"""
Common CLI utilities for formatting and display.
"""

import click
from colorama import Fore, Style
import humanize
from loguru import logger
from typing import Any
from ..clms.types import StreamingServiceResult


def configure_logging(logfile: str | None, loglevel: str) -> None:
    """Configure logging for CLI commands."""
    logger.remove()
    if logfile:
        logger.add(logfile, level=loglevel)
    logger.add(
        lambda m: click.echo(m, err=True), level=loglevel, format="{level}: {message}"
    )


def format_size_display(size_mb: float) -> str:
    """Format size for display with color and download time estimate."""
    if size_mb > 0:
        # Convert MB to bytes for humanize
        size_bytes = int(size_mb * 1024 * 1024)
        size_human = humanize.naturalsize(size_bytes, binary=True)

        # Calculate download time estimate at 20 MB/sec
        download_time_sec = max(10, int(size_mb / 20))
        time_human = humanize.naturaldelta(download_time_sec)

        return f"{Fore.GREEN}{size_human} (~{time_human}){Style.RESET_ALL}"
    else:
        return f"{Fore.YELLOW}unknown{Style.RESET_ALL}"


def format_prepackaged_status(is_prepackaged: bool) -> str:
    """Format prepackaged status with color."""
    if is_prepackaged:
        return f"{Fore.GREEN}✓ Prepackaged{Style.RESET_ALL}"
    else:
        return f"{Fore.GREEN}⚠ On-demand{Style.RESET_ALL}"


def format_download_method(download_method: str) -> str:
    """Format download method with color."""
    if download_method == "direct":
        return f"{Fore.GREEN}Direct{Style.RESET_ALL}"
    elif download_method == "wekeo":
        return f"{Fore.CYAN}WEKEO{Style.RESET_ALL}"
    elif download_method == "clms_api":
        return f"{Fore.YELLOW}CLMS API{Style.RESET_ALL}"
    elif download_method == "special_access":
        return f"{Fore.MAGENTA}Special Access{Style.RESET_ALL}"
    else:
        return f"{Fore.MAGENTA}Unknown{Style.RESET_ALL}"


def format_streaming_capability(
    service_type: str, cap_result: dict[str, Any] | StreamingServiceResult
) -> str:
    """Format streaming capability status with color."""
    # Handle both dict and dataclass formats
    if isinstance(cap_result, StreamingServiceResult):
        status = cap_result.status
        info = cap_result.info
        error = cap_result.error
    else:
        status = cap_result.get("status", "")
        info = cap_result.get("info", "")
        error = cap_result.get("error", "Unknown error")

    if status == "success":
        if info:
            return f"{Fore.GREEN}✓ ({info}){Style.RESET_ALL}"
        else:
            return f"{Fore.GREEN}✓{Style.RESET_ALL}"
    elif status == "error":
        return f"{Fore.RED}✗ ({error}){Style.RESET_ALL}"
    else:
        return f"{Fore.YELLOW}?{Style.RESET_ALL}"


def display_dataset_info(i: int, dataset: dict[str, Any]) -> None:
    """Display formatted dataset information."""
    # Format title with bold
    title = f"{Style.BRIGHT}{dataset['title']}{Style.RESET_ALL}"

    # Format size display
    size_mb = dataset.get("total_size_mb", 0)
    size_display = format_size_display(size_mb)

    # Format prepackaged status
    prepackaged = format_prepackaged_status(dataset.get("is_prepackaged", False))

    # Format download method
    download_method = dataset.get("download_method", "unknown")
    method_display = format_download_method(download_method)

    # Display basic info
    click.echo(f"{i}. {title}")
    click.echo(f"   UID: {dataset['uid']}")
    click.echo(f"   Size: {size_display} | {prepackaged} | {method_display}")

    # Add web URL if available
    web_url = dataset.get("web_url", "")
    if web_url:
        click.echo(f"   URL: {Fore.BLUE}{web_url}{Style.RESET_ALL}")

    # Add streaming services if available
    streaming_services = dataset.get("streaming_services", {})
    streaming_capabilities = dataset.get("streaming_capabilities", {})
    if streaming_services:
        click.echo("   Streaming Services:")
        for service_type, service_url in streaming_services.items():
            service_name = service_type.upper()

            # Get capability test result
            cap_result = streaming_capabilities.get(service_type, {})
            status_indicator = format_streaming_capability(service_type, cap_result)

            click.echo(
                f"     {service_name}: {Fore.CYAN}{service_url}{Style.RESET_ALL} {status_indicator}"
            )

    click.echo(f"   Description: {dataset.get('description', 'N/A')}")


def display_feature_urls(features: list[dict[str, Any]], max_urls: int = 10) -> None:
    """Display direct download URLs for prepackaged features."""
    if not features:
        return

    # Filter features with direct download URLs (not WEKEO or API-only)
    direct_features = []
    for feature in features:
        download_url = feature.get("download_url", "")
        download_method = feature.get("download_method", "")
        prepackaged = feature.get("prepackaged", False)

        # Include features with direct HTTP/HTTPS URLs and prepackaged status
        if (
            download_url.startswith(("http://", "https://"))
            and download_method == "direct"
            and prepackaged
        ):
            direct_features.append(feature)

    if not direct_features:
        return

    # Limit to max_urls
    features_to_show = direct_features[:max_urls]

    click.echo(f"{Fore.CYAN}📁 Direct Download URLs:{Style.RESET_ALL}")

    for i, feature in enumerate(features_to_show, 1):
        filename = feature.get("filename", "unknown_file")
        download_url = feature.get("download_url", "")
        file_size = feature.get("file_size", 0)
        title = feature.get("title", "")

        # Format file size
        if file_size > 0:
            size_mb = file_size / (1024 * 1024)
            if size_mb > 1024:
                size_display = f"{size_mb / 1024:.1f} GB"
            else:
                size_display = f"{size_mb:.1f} MB"
            size_info = f" ({size_display})"
        else:
            size_info = ""

        # Display with numbering and formatting
        click.echo(f"   {i:2d}. {Fore.GREEN}{filename}{Style.RESET_ALL}{size_info}")
        if title and title != filename:
            click.echo(f"       {Fore.YELLOW}{title}{Style.RESET_ALL}")
        click.echo(f"       {Fore.BLUE}{download_url}{Style.RESET_ALL}")

        if i < len(features_to_show):
            click.echo()  # Add spacing between entries

    # Show summary if there are more features
    total_direct = len(direct_features)
    if total_direct > max_urls:
        remaining = total_direct - max_urls
        click.echo()
        click.echo(
            f"   {Fore.YELLOW}... and {remaining} more direct download URL(s) available in the geopackage{Style.RESET_ALL}"
        )
        click.echo(
            f"   {Fore.YELLOW}    You can consider increasing --display-urls K with +{remaining}.{Style.RESET_ALL}"
        )

    click.echo()
