"""Copernicus service collection mappings for CDSE translation.

This module contains mappings for various Copernicus services including:
- COP-DEM (Copernicus Digital Elevation Model)
- S2GLC (Sentinel-2 Global Land Cover)
- GLOBAL_MOSAICS (Sentinel Global Mosaics)
- CLMS (Copernicus Land Monitoring Service)
"""

from typing import ClassVar

# Product-specific mappings for COP-DEM (Copernicus Digital Elevation Model)
COP_DEM_MAPPINGS: ClassVar[dict[str, str]] = {
    # European 10m resolution collections
    "cop-dem-eea-10-dged": "cop-dem-eea-10-dged",
    "cop-dem-eea-10-insp": "cop-dem-eea-10-insp",
    "eea-10-dged": "cop-dem-eea-10-dged",
    "eea-10-insp": "cop-dem-eea-10-insp",
    "cop-dem-europe-10m": "cop-dem-eea-10-dged",
    "cop-dem-europe-10m-dged": "cop-dem-eea-10-dged",
    "cop-dem-europe-10m-insp": "cop-dem-eea-10-insp",
    # Global 30m resolution collections
    "cop-dem-glo-30-dged": "cop-dem-glo-30-dged",
    "cop-dem-glo-30-dted": "cop-dem-glo-30-dted",
    "glo-30-dged": "cop-dem-glo-30-dged",
    "glo-30-dted": "cop-dem-glo-30-dted",
    "cop-dem-global-30m": "cop-dem-glo-30-dged",
    "cop-dem-global-30m-dged": "cop-dem-glo-30-dged",
    "cop-dem-global-30m-dted": "cop-dem-glo-30-dted",
    # Global 90m resolution collections
    "cop-dem-glo-90-dged": "cop-dem-glo-90-dged",
    "cop-dem-glo-90-dted": "cop-dem-glo-90-dted",
    "glo-90-dged": "cop-dem-glo-90-dged",
    "glo-90-dted": "cop-dem-glo-90-dted",
    "cop-dem-global-90m": "cop-dem-glo-90-dged",
    "cop-dem-global-90m-dged": "cop-dem-glo-90-dged",
    "cop-dem-global-90m-dted": "cop-dem-glo-90-dted",
    # Reprocessed global 30m resolution collections
    "cop-dem-glo-30-dged-r": "cop-dem-glo-30-dged-r",
    "cop-dem-glo-30-dted-r": "cop-dem-glo-30-dted-r",
    "glo-30-dged-r": "cop-dem-glo-30-dged-r",
    "glo-30-dted-r": "cop-dem-glo-30-dted-r",
    "cop-dem-global-30m-dged-r": "cop-dem-glo-30-dged-r",
    "cop-dem-global-30m-dted-r": "cop-dem-glo-30-dted-r",
    "cop-dem-global-30m-reprocessed": "cop-dem-glo-30-dged-r",
    "cop-dem-30m-reprocessed": "cop-dem-glo-30-dged-r",
    # User-friendly aliases
    "cop-dem-10m": "cop-dem-eea-10-dged",
    "cop-dem-30m": "cop-dem-glo-30-dged",
    "cop-dem-90m": "cop-dem-glo-90-dged",
    "cop-dem-europe": "cop-dem-eea-10-dged",
    "cop-dem-global": "cop-dem-glo-30-dged",
    "dem-10m": "cop-dem-eea-10-dged",
    "dem-30m": "cop-dem-glo-30-dged",
    "dem-90m": "cop-dem-glo-90-dged",
    "dem-europe": "cop-dem-eea-10-dged",
    "dem-global": "cop-dem-glo-30-dged",
    "elevation-10m": "cop-dem-eea-10-dged",
    "elevation-30m": "cop-dem-glo-30-dged",
    "elevation-90m": "cop-dem-glo-90-dged",
    "elevation-europe": "cop-dem-eea-10-dged",
    "elevation-global": "cop-dem-glo-30-dged",
    # Format type aliases (DGED = Digital Elevation Grid, DTED = Digital Terrain Elevation Data)
    "cop-dem-dged": "cop-dem-glo-30-dged",
    "cop-dem-dted": "cop-dem-glo-30-dted",
    "dged": "cop-dem-glo-30-dged",
    "dted": "cop-dem-glo-30-dted",
    "digital-elevation-grid": "cop-dem-glo-30-dged",
    "digital-terrain-elevation-data": "cop-dem-glo-30-dted",
    # Resolution and region combination aliases
    "cop-dem-europe-10": "cop-dem-eea-10-dged",
    "cop-dem-global-30": "cop-dem-glo-30-dged",
    "cop-dem-global-90": "cop-dem-glo-90-dged",
    "copernicus-dem-10m": "cop-dem-eea-10-dged",
    "copernicus-dem-30m": "cop-dem-glo-30-dged",
    "copernicus-dem-90m": "cop-dem-glo-90-dged",
    "copernicus-dem-europe": "cop-dem-eea-10-dged",
    "copernicus-dem-global": "cop-dem-glo-30-dged",
}

# Product-specific mappings for S2GLC (Sentinel-2 Global Land Cover)
S2GLC_MAPPINGS: ClassVar[dict[str, str]] = {
    # Primary S2GLC collection
    "S2GLC": "S2GLC",
    "s2glc": "S2GLC",
    # User-friendly aliases
    "sentinel-2-global-land-cover": "S2GLC",
    "sentinel-2-land-cover": "S2GLC",
    "s2-global-land-cover": "S2GLC",
    "s2-land-cover": "S2GLC",
    "global-land-cover": "S2GLC",
    "land-cover-10m": "S2GLC",
    "sentinel-2-glc": "S2GLC",
    "s2-glc": "S2GLC",
    # Geographic variants (based on research findings)
    "s2glc-europe": "S2GLC",  # Europe 2017 coverage
    "s2glc-poland": "S2GLC",  # Poland 2019-2021 coverage
    "s2glc-europe-2017": "S2GLC",
    "s2glc-poland-2019-2021": "S2GLC",
    "sentinel-2-land-cover-europe": "S2GLC",
    "sentinel-2-land-cover-poland": "S2GLC",
    # Resolution and classification specific aliases
    "10m-land-cover": "S2GLC",
    "sentinel-2-10m-lc": "S2GLC",
    "s2-10m-lc": "S2GLC",
    "land-classification-10m": "S2GLC",
}

# Product-specific mappings for GLOBAL-MOSAICS (Sentinel Global Mosaics)
GLOBAL_MOSAICS_MAPPINGS: ClassVar[dict[str, str]] = {
    # Sentinel-1 Global Mosaics (Monthly)
    "sentinel-1-global-mosaics": "sentinel-1-global-mosaics",
    "sentinel-1-monthly-mosaics": "sentinel-1-global-mosaics",
    "s1-global-mosaics": "sentinel-1-global-mosaics",
    "s1-monthly-mosaics": "sentinel-1-global-mosaics",
    "sentinel-1-iw-mosaics": "sentinel-1-global-mosaics",
    "sentinel-1-dh-mosaics": "sentinel-1-global-mosaics",
    "s1-iw-mosaics": "sentinel-1-global-mosaics",
    "s1-dh-mosaics": "sentinel-1-global-mosaics",
    "sar-monthly-mosaics": "sentinel-1-global-mosaics",
    "sar-global-mosaics": "sentinel-1-global-mosaics",
    # Sentinel-2 Global Mosaics (Quarterly Cloudless)
    "sentinel-2-global-mosaics": "sentinel-2-global-mosaics",
    "sentinel-2-quarterly-mosaics": "sentinel-2-global-mosaics",
    "sentinel-2-cloudless-mosaics": "sentinel-2-global-mosaics",
    "s2-global-mosaics": "sentinel-2-global-mosaics",
    "s2-quarterly-mosaics": "sentinel-2-global-mosaics",
    "s2-cloudless-mosaics": "sentinel-2-global-mosaics",
    "quarterly-cloudless-mosaics": "sentinel-2-global-mosaics",
    "optical-quarterly-mosaics": "sentinel-2-global-mosaics",
    "optical-global-mosaics": "sentinel-2-global-mosaics",
    # Temporal specific aliases
    "global-mosaics-monthly": "sentinel-1-global-mosaics",
    "global-mosaics-quarterly": "sentinel-2-global-mosaics",
    "monthly-sar-mosaics": "sentinel-1-global-mosaics",
    "quarterly-optical-mosaics": "sentinel-2-global-mosaics",
    # Generic aliases that default to Sentinel-2
    "global-mosaics": "sentinel-2-global-mosaics",
    "cloudless-mosaics": "sentinel-2-global-mosaics",
    "terrain-corrected-mosaics": "sentinel-1-global-mosaics",
    "backscatter-mosaics": "sentinel-1-global-mosaics",
}

# Product-specific mappings for CLMS (Copernicus Land Monitoring Service)
CLMS_MAPPINGS: ClassVar[dict[str, str]] = {
    # Global Land Cover collections
    "clms-global-lc": "clms-global-lc",
    "clms-global-land-cover": "clms-global-lc",
    "clms-lc-global-100m-yearly-v3": "clms-lc-global-100m-yearly-v3",
    "clms-lcm-global-10m-yearly-v1": "clms-lcm-global-10m-yearly-v1",
    "clms-tcd-pantropical-10m-yearly-v1": "clms-tcd-pantropical-10m-yearly-v1",
    # Bio-geophysical Parameters - Soil Moisture
    "clms-ssm-europe-1km-daily-v1": "clms-ssm-europe-1km-daily-v1",
    "clms-soil-moisture": "clms-ssm-europe-1km-daily-v1",
    "clms-ssm": "clms-ssm-europe-1km-daily-v1",
    # Bio-geophysical Parameters - Snow
    "clms-sce-europe-500m-daily-v1": "clms-sce-europe-500m-daily-v1",
    "clms-sce-northernhemisphere-1km-daily-v1": "clms-sce-northernhemisphere-1km-daily-v1",
    "clms-swe-northernhemisphere-5km-daily-v1": "clms-swe-northernhemisphere-5km-daily-v1",
    "clms-swe-northernhemisphere-5km-daily-v2": "clms-swe-northernhemisphere-5km-daily-v2",
    "clms-snow-cover": "clms-sce-europe-500m-daily-v1",
    "clms-snow-water": "clms-swe-northernhemisphere-5km-daily-v2",
    "clms-sce": "clms-sce-europe-500m-daily-v1",
    "clms-swe": "clms-swe-northernhemisphere-5km-daily-v2",
    # Bio-geophysical Parameters - Temperature and Reflectance
    "clms-lst": "clms-lst-global-1km-10daily-v2",
    "clms-lst-global-1km-10daily-v2": "clms-lst-global-1km-10daily-v2",
    "clms-lst-global-1km-hourly-v2": "clms-lst-global-1km-hourly-v2",
    "clms-toc-global-300m-daily-v2": "clms-toc-global-300m-daily-v2",
    "clms-land-surface-temperature": "clms-lst-global-1km-10daily-v2",
    "clms-surface-reflectance": "clms-toc-global-300m-daily-v2",
    "clms-toc": "clms-toc-global-300m-daily-v2",
    # Bio-geophysical Parameters - Vegetation
    "clms-ba-global-300m-monthly-v3": "clms-ba-global-300m-monthly-v3",
    "clms-ba-global-300m-daily-v3": "clms-ba-global-300m-daily-v3",
    "clms-burnt-area": "clms-ba-global-300m-monthly-v3",
    "clms-ba": "clms-ba-global-300m-monthly-v3",
    "clms-fapar": "clms-fapar-global-300m-10daily-v2",
    "clms-fapar-global-300m-10daily-v2": "clms-fapar-global-300m-10daily-v2",
    "clms-fcover": "clms-fcover-global-300m-10daily-v2",
    "clms-fcover-global-300m-10daily-v2": "clms-fcover-global-300m-10daily-v2",
    "clms-lai": "clms-lai-global-300m-10daily-v2",
    "clms-lai-global-300m-10daily-v2": "clms-lai-global-300m-10daily-v2",
    "clms-ndvi": "clms-ndvi-global-300m-10daily-v2",
    "clms-ndvi-global-300m-10daily-v2": "clms-ndvi-global-300m-10daily-v2",
    "clms-vegetation-indices": "clms-ndvi-global-300m-10daily-v2",
    "clms-vegetation-properties": "clms-fapar-global-300m-10daily-v2",
    "clms-gdmp": "clms-gdmp-global-300m-10daily-v3",
    "clms-gdmp-global-300m-10daily-v3": "clms-gdmp-global-300m-10daily-v3",
    "clms-dry-matter": "clms-gdmp-global-300m-10daily-v3",
    # Bio-geophysical Parameters - Water Bodies
    "clms-wb-global-100m-monthly-v1": "clms-wb-global-100m-monthly-v1",
    "clms-wb-global-300m-monthly-v2": "clms-wb-global-300m-monthly-v2",
    "clms-water-bodies": "clms-wb-global-300m-monthly-v2",
    "clms-wb": "clms-wb-global-300m-monthly-v2",
    "clms-water": "clms-wb-global-300m-monthly-v2",
    "clms-lake-water-quality": "clms-lwq-global-300m-daily-v1",
    "clms-lwq-global-300m-daily-v1": "clms-lwq-global-300m-daily-v1",
    "clms-lwq": "clms-lwq-global-300m-daily-v1",
    "clms-river-lake-ice": "clms-rlie-global-1km-daily-v1",
    "clms-rlie-global-1km-daily-v1": "clms-rlie-global-1km-daily-v1",
    "clms-rlie": "clms-rlie-global-1km-daily-v1",
    # New LCFM (Land Cover and Forest Monitoring) Product Suite
    "clms-lcfm": "clms-lcfm-global-10m-yearly-v1",
    "clms-lcfm-global-10m-yearly-v1": "clms-lcfm-global-10m-yearly-v1",
    "clms-land-cover-forest": "clms-lcfm-global-10m-yearly-v1",
    "clms-forest-monitoring": "clms-lcfm-global-10m-yearly-v1",
    # Priority Area Monitoring (Hot Spots)
    "clms-hotspots": "clms-hotspots-global-10m-v1",
    "clms-hotspots-global-10m-v1": "clms-hotspots-global-10m-v1",
    "clms-priority-areas": "clms-hotspots-global-10m-v1",
    # European datasets (planned for later release)
    "clms-europe": "clms-europe-land-cover-v1",
    "clms-europe-land-cover-v1": "clms-europe-land-cover-v1",
    "clms-eu": "clms-europe-land-cover-v1",
    "clms-corine": "clms-corine-land-cover-v2",
    "clms-corine-land-cover-v2": "clms-corine-land-cover-v2",
    "clms-urban-atlas": "clms-urban-atlas-v2",
    "clms-urban-atlas-v2": "clms-urban-atlas-v2",
    "clms-coastal-zones": "clms-coastal-zones-v1",
    "clms-coastal-zones-v1": "clms-coastal-zones-v1",
    "clms-riparian-zones": "clms-riparian-zones-v1",
    "clms-riparian-zones-v1": "clms-riparian-zones-v1",
    # Short aliases for common usage
    "clms-lc": "clms-global-lc",
    "clms-lst-hourly": "clms-lst-global-1km-hourly-v2",
    "clms-lst-10daily": "clms-lst-global-1km-10daily-v2",
    "clms-ba-monthly": "clms-ba-global-300m-monthly-v3",
    "clms-ba-daily": "clms-ba-global-300m-daily-v3",
    "clms-ndvi-10daily": "clms-ndvi-global-300m-10daily-v2",
    "clms-fapar-10daily": "clms-fapar-global-300m-10daily-v2",
    "clms-fcover-10daily": "clms-fcover-global-300m-10daily-v2",
    "clms-lai-10daily": "clms-lai-global-300m-10daily-v2",
    "clms-gdmp-10daily": "clms-gdmp-global-300m-10daily-v3",
    "clms-wb-100m": "clms-wb-global-100m-monthly-v1",
    "clms-wb-300m": "clms-wb-global-300m-monthly-v2",
    "clms-sce-europe": "clms-sce-europe-500m-daily-v1",
    "clms-sce-nh": "clms-sce-northernhemisphere-1km-daily-v1",
    "clms-swe-nh": "clms-swe-northernhemisphere-5km-daily-v2",
    "clms-ssm-europe": "clms-ssm-europe-1km-daily-v1",
}
