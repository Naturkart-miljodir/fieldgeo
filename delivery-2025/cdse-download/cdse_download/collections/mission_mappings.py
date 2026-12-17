"""Mission-level mappings for CDSE collection translation.

This module contains the high-level mission mappings that map user-friendly
mission names to default collection IDs. These are the most commonly used
mappings for casual users who want to access a mission's main data products.
"""

from typing import ClassVar

# Mission-level mappings - user-friendly names to default collection IDs
MISSION_MAPPINGS: ClassVar[dict[str, str]] = {
    # Sentinel missions
    "sentinel-1": "sentinel-1-grd",
    "sentinel1": "sentinel-1-grd",
    "s1": "sentinel-1-grd",
    "sentinel-2": "sentinel-2-l2a",
    "sentinel2": "sentinel-2-l2a",
    "s2": "sentinel-2-l2a",
    "sentinel-3": "sentinel-3-olci-1-efr-nrt",
    "sentinel3": "sentinel-3-olci-1-efr-nrt",
    "s3": "sentinel-3-olci-1-efr-nrt",
    "sentinel-5p": "sentinel-5p-l2-no2-offl",
    "sentinel5p": "sentinel-5p-l2-no2-offl",
    "s5p": "sentinel-5p-l2-no2-offl",
    "sentinel-6": "sentinel-6",
    "sentinel6": "sentinel-6",
    "s6": "sentinel-6",
    # Landsat missions
    "landsat": "landsat-8-l1",
    "landsat-8": "landsat-8-l1",
    "landsat8": "landsat-8-l1",
    "l8": "landsat-8-l1",
    "landsat-9": "landsat-9-l1",
    "landsat9": "landsat-9-l1",
    "l9": "landsat-9-l1",
    # CLMS (Copernicus Land Monitoring Service) missions
    "clms": "clms-global-lc",
    "land-monitoring": "clms-global-lc",
    "copernicus-land": "clms-global-lc",
    "land-cover": "clms-global-lc",
    "clms-global": "clms-global-lc",
    "clms-land-cover": "clms-global-lc",
    # COP-DEM (Copernicus Digital Elevation Model) missions
    "cop-dem": "cop-dem-glo-30-dged",
    "copernicus-dem": "cop-dem-glo-30-dged",
    "dem": "cop-dem-glo-30-dged",
    "elevation": "cop-dem-glo-30-dged",
    "digital-elevation-model": "cop-dem-glo-30-dged",
    "dtm": "cop-dem-glo-30-dged",
    "terrain": "cop-dem-glo-30-dged",
    # S2GLC (Sentinel-2 Global Land Cover) missions
    "s2glc": "S2GLC",
    "sentinel-2-global-land-cover": "S2GLC",
    "sentinel-2-land-cover": "S2GLC",
    "land-cover-10m": "S2GLC",
    "global-land-cover": "S2GLC",
    "s2-land-cover": "S2GLC",
    # GLOBAL-MOSAICS (Sentinel Global Mosaics) missions
    "global-mosaics": "sentinel-2-global-mosaics",
    "sentinel-global-mosaics": "sentinel-2-global-mosaics",
    "sentinel-mosaics": "sentinel-2-global-mosaics",
    "mosaics": "sentinel-2-global-mosaics",
    "cloudless-mosaics": "sentinel-2-global-mosaics",
    "quarterly-mosaics": "sentinel-2-global-mosaics",
    "sentinel-1-mosaics": "sentinel-1-global-mosaics",
    "sentinel-2-mosaics": "sentinel-2-global-mosaics",
    "s1-mosaics": "sentinel-1-global-mosaics",
    "s2-mosaics": "sentinel-2-global-mosaics",
}
