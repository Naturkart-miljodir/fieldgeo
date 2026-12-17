"""Copernicus services collection mappings for CDSE translation.

This module contains mappings for various Copernicus services including:
- CCM (Copernicus Contributing Missions)
- CEMS (Copernicus Emergency Management Service)
- CMEMS (Copernicus Marine Environment Monitoring Service)
- CAMS (Copernicus Atmosphere Monitoring Service)
"""

from typing import ClassVar

# Product-specific mappings for CCM (Copernicus Contributing Missions)
CCM_MAPPINGS: ClassVar[dict[str, str]] = {
    # VHR (Very High Resolution) Optical Collections - All map to ccm-optical
    "vhr-image-2024": "ccm-optical",
    "vhr-image-2021": "ccm-optical",
    "vhr-image-2018": "ccm-optical",
    "vhr-image-2018-enhanced": "ccm-optical",
    "vhr-image-2015": "ccm-optical",
    "VHR_IMAGE_2024": "ccm-optical",
    "VHR_IMAGE_2021": "ccm-optical",
    "VHR_IMAGE_2018": "ccm-optical",
    "VHR_IMAGE_2018_ENHANCED": "ccm-optical",
    "VHR_IMAGE_2015": "ccm-optical",
    "vhr-europe-2024": "ccm-optical",
    "vhr-europe-2021": "ccm-optical",
    "vhr-europe-2018": "ccm-optical",
    "vhr-europe-2015": "ccm-optical",
    "very-high-resolution-2024": "ccm-optical",
    "very-high-resolution-2021": "ccm-optical",
    "very-high-resolution-2018": "ccm-optical",
    "ccm-vhr-2024": "ccm-optical",
    "ccm-vhr-2021": "ccm-optical",
    "ccm-vhr-2018": "ccm-optical",
    # HR (High Resolution) Collections - Map to ccm-optical
    "hr-image-2015": "ccm-optical",
    "HR_IMAGE_2015": "ccm-optical",
    "hr-europe-2015": "ccm-optical",
    "high-resolution-2015": "ccm-optical",
    "eur-hr2-multitemp": "ccm-optical",
    "EUR_HR2_MULTITEMP": "ccm-optical",
    "hr-europe-monthly-2015": "ccm-optical",
    # MR (Medium Resolution) Collections - Map to ccm-optical
    "mr-image-2015": "ccm-optical",
    "MR_IMAGE_2015": "ccm-optical",
    "mr-europe-2015": "ccm-optical",
    "medium-resolution-2015": "ccm-optical",
    # Urban Atlas Collections - Map to ccm-optical
    "vhr-urban-atlas-2012": "ccm-optical",
    "VHR1-2_Urban_Atlas_2012": "ccm-optical",
    "urban-atlas-2012": "ccm-optical",
    "urban-atlas-vhr-2012": "ccm-optical",
    "ccm-urban-atlas": "ccm-optical",
    "dap-mg2b-01": "ccm-optical",
    "DAP_MG2b_01": "ccm-optical",
    "dap-mg2b-02": "ccm-optical",
    "DAP_MG2b_02": "ccm-optical",
    "vhr-urban-atlas-2006": "ccm-optical",
    "vhr-urban-atlas-2009": "ccm-optical",
    "urban-atlas-2006": "ccm-optical",
    "urban-atlas-2009": "ccm-optical",
    # SAR Sea Ice Collections - Map to ccm-sar
    "sar-sea-ice": "ccm-sar",
    "SAR_SEA_ICE": "ccm-sar",
    "ccm-sar-sea-ice": "ccm-sar",
    "sar-ice-monitoring": "ccm-sar",
    "sea-ice-sar": "ccm-sar",
    "ice-monitoring": "ccm-sar",
    "arctic-sea-ice": "ccm-sar",
    "antarctic-sea-ice": "ccm-sar",
    "baltic-sea-ice": "ccm-sar",
    "dwh-mg1-core-11": "ccm-sar",
    "DWH_MG1_CORE_11": "ccm-sar",
    # Legacy HR/MR Europe Collections - Map to ccm-optical
    "dap-mg2-3-01": "ccm-optical",
    "DAP_MG2-3_01": "ccm-optical",
    "dwh-mg2-core-02": "ccm-optical",
    "DWH_MG2_CORE_02": "ccm-optical",
    "dwh-mg2-core-01": "ccm-optical",
    "DWH_MG2_CORE_01": "ccm-optical",
    "hr-europe-2006": "ccm-optical",
    "hr-europe-2009": "ccm-optical",
    "hr-europe-2011-2013": "ccm-optical",
    # Sub-Saharan Africa Collections - Map to ccm-optical
    "dwh-mg2-core-09": "ccm-optical",
    "DWH_MG2_CORE_09": "ccm-optical",
    "hr-sub-saharan": "ccm-optical",
    "hr-sub-saharan-2011-2013": "ccm-optical",
    "ccm-africa": "ccm-optical",
    # VHR DEM Collection - Map to ccm-dem
    "dem-vhr-2018": "ccm-dem",
    "DEM_VHR_2018": "ccm-dem",
    "vhr-dem-2018": "ccm-dem",
    "very-high-resolution-dem": "ccm-dem",
    # VHR Europe Legacy Collections - Map to ccm-optical
    "dwh-mg2b-core-03": "ccm-optical",
    "DWH_MG2b_CORE_03": "ccm-optical",
    "vhr-europe-2011-2013": "ccm-optical",
    # Monthly Europe Collections - Map to ccm-optical
    "dwh-mg2-3-core-08": "ccm-optical",
    "DWH_MG2-3_CORE_08": "ccm-optical",
    "mr-europe-monthly-2011-2012": "ccm-optical",
    # COP-DEM EEA Collections - Map to ccm-dem
    "COP-DEM_EEA-10-DGED": "ccm-dem",
    "cop-dem-eea": "ccm-dem",
    "copernicus-dem-eea": "ccm-dem",
    "dem-eea-10m": "ccm-dem",
    # Generic CCM aliases - map to actual CDSE collection names
    "ccm": "ccm-optical",  # Default to ccm-optical
    "CCM": "ccm-optical",  # Default to ccm-optical
    "contributing-missions": "ccm-optical",
    "copernicus-contributing-missions": "ccm-optical",
    "ccm-vhr": "ccm-optical",
    "ccm-optical": "ccm-optical",  # Keep as-is - this is the actual CDSE collection
    "ccm-europe": "ccm-optical",
    "vhr-europe": "ccm-optical",
    "very-high-resolution": "ccm-optical",
    "high-resolution-optical": "ccm-optical",
    "medium-resolution-optical": "ccm-optical",
    "ccm-sar": "ccm-sar",  # Keep as-is - this is the actual CDSE collection
    "ccm-dem": "ccm-dem",  # Keep as-is - this is the actual CDSE collection
}

# Product-specific mappings for CEMS (Copernicus Emergency Management Service)
CEMS_MAPPINGS: ClassVar[dict[str, str]] = {
    # Emergency Management Service Rapid Mapping
    "cems": "CEMS",
    "cems-rapid-mapping": "CEMS",
    "emergency-management": "CEMS",
    "rapid-mapping": "CEMS",
    "disaster-mapping": "CEMS",
    "flood-mapping": "CEMS",
    "fire-mapping": "CEMS",
    "earthquake-mapping": "CEMS",
    "cems-floods": "CEMS",
    "cems-fires": "CEMS",
    "cems-earthquakes": "CEMS",
    "cems-storms": "CEMS",
    "cems-volcanic": "CEMS",
    "cems-humanitarian": "CEMS",
    "emergency-response": "CEMS",
    "disaster-response": "CEMS",
    "copernicus-emergency": "CEMS",
    "CEMS": "CEMS",
}

# Product-specific mappings for CMEMS (Copernicus Marine Environment Monitoring Service)
CMEMS_MAPPINGS: ClassVar[dict[str, str]] = {
    # Marine Environment Monitoring Service
    "cmems": "CMEMS",
    "marine-monitoring": "CMEMS",
    "ocean-monitoring": "CMEMS",
    "marine-environment": "CMEMS",
    "oceanographic-data": "CMEMS",
    "sea-surface-temperature": "CMEMS",
    "ocean-currents": "CMEMS",
    "sea-level": "CMEMS",
    "ocean-color": "CMEMS",
    "marine-physics": "CMEMS",
    "marine-biogeochemistry": "CMEMS",
    "cmems-nrt": "CMEMS",
    "cmems-rep": "CMEMS",
    "cmems-global": "CMEMS",
    "cmems-regional": "CMEMS",
    "copernicus-marine": "CMEMS",
    "CMEMS": "CMEMS",
}

# Product-specific mappings for CAMS (Copernicus Atmosphere Monitoring Service)
CAMS_MAPPINGS: ClassVar[dict[str, str]] = {
    # Atmosphere Monitoring Service
    "cams": "CAMS",
    "atmosphere-monitoring": "CAMS",
    "atmospheric-composition": "CAMS",
    "air-quality": "CAMS",
    "greenhouse-gases": "CAMS",
    "aerosols": "CAMS",
    "ozone": "CAMS",
    "trace-gases": "CAMS",
    "atmospheric-forecast": "CAMS",
    "atmospheric-reanalysis": "CAMS",
    "cams-global": "CAMS",
    "cams-europe": "CAMS",
    "cams-regional": "CAMS",
    "cams-nrt": "CAMS",
    "cams-reanalysis": "CAMS",
    "copernicus-atmosphere": "CAMS",
    "CAMS": "CAMS",
}
