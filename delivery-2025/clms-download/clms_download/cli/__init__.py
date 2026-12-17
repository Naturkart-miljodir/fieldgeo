"""
CLI commands for CLMS (Copernicus Land Monitoring Service) data download.
"""

from colorama import init

from .commands import query_cli, download_cli

# Initialize colorama
init()

__all__ = ["query_cli", "download_cli"]
