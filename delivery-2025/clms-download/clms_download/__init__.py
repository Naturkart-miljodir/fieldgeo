"""
CLMS Download - Copernicus Land Monitoring Service data downloader.
"""

from .api import CLMSClient
from .auth import CLMSAuth
from .download import CLMSDownloader
from .wekeo import WEKEOAuth, WEKEOClient, WEKEODownloader

__all__ = [
    "CLMSClient",
    "CLMSAuth",
    "CLMSDownloader",
    "WEKEOAuth",
    "WEKEOClient",
    "WEKEODownloader",
]

__version__ = "0.1.0"


def main() -> None:
    print("Hello from clms-download!")
    print("Use 'clms-query' to search and query datasets")
    print("Use 'clms-download' to download from geopackage files")
