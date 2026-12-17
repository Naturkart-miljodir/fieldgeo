# CDSE Download Tool - Supported Collections and Data Types

This document provides a comprehensive list of all collections and data types that can be downloaded using the CDSE Download Tool.

## Overview

The CDSE Download Tool supports **over 150 unique collection IDs** across multiple satellite missions and Copernicus services, including:

- **7 Sentinel missions** (Sentinel-1, 2, 3, 5P, 6)
- **4 Landsat missions** (Landsat-5, 7, 8, 9)
- **8 Copernicus service categories** (COP-DEM, S2GLC, Global Mosaics, CLMS, CCM, CEMS, CMEMS, CAMS)
- **4 historical missions** (ENVISAT, SMOS, TERRAAQUA, SUOMI-NPP)

## Sentinel Missions

### Sentinel-1 (SAR - Synthetic Aperture Radar)

**Primary Products:**
- `sentinel-1-grd` - Ground Range Detected (primary SAR product)
- `sentinel-1-rtc` - Radiometrically Terrain Corrected

**Supported Product Types:** GRD, SLC, OCN, RAW (all currently map to GRD)

**Note:** Only GRD products are currently available in CDSE

### Sentinel-2 (Multi-Spectral Imaging)

**Collection IDs:**
- `sentinel-2-l1c` - Level-1C Top of Atmosphere Reflectance
- `sentinel-2-l2a` - Level-2A Bottom of Atmosphere Reflectance

**Processing Levels:** L1C, L2A

### Sentinel-3 (Ocean and Land Monitoring)

#### OLCI (Ocean and Land Color Instrument)
**Near Real-Time (NRT):**
- `sentinel-3-olci-1-efr-nrt` - Earth Full Resolution
- `sentinel-3-olci-1-err-nrt` - Earth Reduced Resolution
- `sentinel-3-olci-2-lfr-nrt` - Land Full Resolution
- `sentinel-3-olci-2-lrr-nrt` - Land Reduced Resolution
- `sentinel-3-olci-2-wfr-nrt` - Water Full Resolution
- `sentinel-3-olci-2-wrr-nrt` - Water Reduced Resolution

**Non-Time Critical (NTC):**
- `sentinel-3-olci-1-efr-ntc`, `sentinel-3-olci-1-err-ntc`
- `sentinel-3-olci-2-lfr-ntc`, `sentinel-3-olci-2-lrr-ntc`
- `sentinel-3-olci-2-wfr-ntc`, `sentinel-3-olci-2-wrr-ntc`
- `sentinel-3-olci-2-otci-ntc` - OLCI Terrestrial Chlorophyll Index
- `sentinel-3-olci-2-ogvi-ntc` - OLCI Global Vegetation Index
- `sentinel-3-olci-2-iga-ntc` - Integrated Global Atmosphere
- `sentinel-3-olci-2-iwv-ntc` - Integrated Water Vapor
- `sentinel-3-olci-2-par-ntc` - Photosynthetically Active Radiation
- `sentinel-3-olci-2-rc-ntc` - Rayleigh Corrected
- `sentinel-3-olci-2-chl-ntc` - Chlorophyll
- `sentinel-3-olci-2-tsm-ntc` - Total Suspended Matter

#### SLSTR (Sea and Land Surface Temperature Radiometer)
**Near Real-Time (NRT):**
- `sentinel-3-sl-1-rbt-nrt` - Brightness Temperature
- `sentinel-3-sl-2-lst-nrt` - Land Surface Temperature
- `sentinel-3-sl-2-frp-nrt` - Fire Radiative Power
- `sentinel-3-sl-2-wst-nrt` - Water Surface Temperature

**Non-Time Critical (NTC):**
- `sentinel-3-sl-1-rbt-ntc`, `sentinel-3-sl-2-lst-ntc`
- `sentinel-3-sl-2-frp-ntc`, `sentinel-3-sl-2-wst-ntc`

#### SRAL (SAR Altimeter)
**Near Real-Time (NRT):**
- `sentinel-3-sr-1-sra-nrt` - SAR Altimetry L1
- `sentinel-3-sr-2-lan-nrt` - Land Altimetry L2
- `sentinel-3-sr-2-wat-nrt` - Water Altimetry L2

**Non-Time Critical (NTC):**
- `sentinel-3-sr-1-sra-ntc`, `sentinel-3-sr-2-lan-ntc`, `sentinel-3-sr-2-wat-ntc`
- `sentinel-3-sr-1-sra-a-ntc`, `sentinel-3-sr-1-sra-bs-ntc` - Enhanced products

#### SYNERGY
**Short Time Critical (STC):**
- `sentinel-3-syn-2-syn-stc`, `sentinel-3-syn-2-v10-stc`
- `sentinel-3-syn-2-vg1-stc`, `sentinel-3-syn-2-vgp-stc`

**Non-Time Critical (NTC):**
- `sentinel-3-syn-1-syn-ntc`, `sentinel-3-syn-2-syn-ntc`
- `sentinel-3-syn-2-v10-ntc`, `sentinel-3-syn-2-vg1-ntc`, `sentinel-3-syn-2-vgp-ntc`

**Aerosol Products:**
- `sentinel-3-syn-2-aod-nrt`, `sentinel-3-syn-2-aod-ntc`, `sentinel-3-syn-2-aer-ntc`

**Timeliness Modes:** NRT (Near Real-Time), NTC (Non-Time Critical), STC (Short Time Critical)

### Sentinel-5P (Atmospheric Monitoring)

#### Level 2 Atmospheric Products

**Gas Concentrations (OFFL/NRTI/RPRO timeliness modes):**
- `sentinel-5p-l2-no2-*` - Nitrogen Dioxide
- `sentinel-5p-l2-o3-*` - Ozone Total Column
- `sentinel-5p-l2-so2-*` - Sulfur Dioxide
- `sentinel-5p-l2-ch4-*` - Methane
- `sentinel-5p-l2-co-*` - Carbon Monoxide
- `sentinel-5p-l2-hcho-*` - Formaldehyde

**Aerosol Products:**
- `sentinel-5p-l2-aer-ai-*` - Aerosol Index
- `sentinel-5p-l2-aer-lh-*` - Aerosol Layer Height

**Cloud & Ozone Products:**
- `sentinel-5p-l2-cloud-*` - Cloud Properties
- `sentinel-5p-l2-o3-pr-*` - Ozone Profile
- `sentinel-5p-l2-o3-tcl-*` - Ozone Total Column

#### Level 1B Radiance Products
**Spectral Bands (BD1-BD8):**
- `sentinel-5p-l1-ra-bd1-*` through `sentinel-5p-l1-ra-bd8-*`

#### Level 2 Normalized Radiance
- `sentinel-5p-l2-np-bd3-*`, `sentinel-5p-l2-np-bd6-*`, `sentinel-5p-l2-np-bd7-*`

**Timeliness Modes:**
- OFFL (Offline) - default, highest quality
- NRTI (Near Real-Time) - faster availability
- RPRO (Reprocessed) - improved processing

### Sentinel-6 (Altimetry)
- `sentinel-6` - Jason-CS/Sentinel-6 radar altimetry

## Landsat Missions

### Current Landsat (8, 9)
**Landsat-8:**
- `landsat-8-l1` - Level-1 Top of Atmosphere Reflectance
- `landsat-8-l2` - Level-2 Surface Reflectance

**Landsat-9:**
- `landsat-9-l1` - Level-1 Top of Atmosphere Reflectance
- `landsat-9-l2` - Level-2 Surface Reflectance

### Historical Landsat (5, 7, 8-ESA)
- `LANDSAT-5` - Thematic Mapper
- `LANDSAT-7` - Enhanced Thematic Mapper+
- `LANDSAT-8-ESA` - ESA-archived Landsat-8

**Processing Levels:** L1 (Level-1), L2 (Level-2)

## Copernicus Services

### COP-DEM (Digital Elevation Model)

#### European Collections (10m resolution)
- `cop-dem-eea-10-dged` - Digital Elevation Grid
- `cop-dem-eea-10-insp` - INSPIRE Compliant

#### Global Collections (30m resolution)
- `cop-dem-glo-30-dged` - Digital Elevation Grid
- `cop-dem-glo-30-dted` - Digital Terrain Elevation Data
- `cop-dem-glo-30-dged-r` - Reprocessed DEM
- `cop-dem-glo-30-dted-r` - Reprocessed DTED

#### Global Collections (90m resolution)
- `cop-dem-glo-90-dged` - Digital Elevation Grid
- `cop-dem-glo-90-dted` - Digital Terrain Elevation Data

**Available Resolutions:** 10m (Europe only), 30m (Global), 90m (Global)
**Formats:** DGED, DTED, INSP (INSPIRE)

### S2GLC (Sentinel-2 Global Land Cover)
- `S2GLC` - 10m resolution land cover maps
  - Coverage: Europe 2017, Poland 2019-2021

### Global Mosaics
- `sentinel-1-global-mosaics` - Monthly SAR backscatter mosaics
- `sentinel-2-global-mosaics` - Quarterly cloudless optical mosaics

### CLMS (Copernicus Land Monitoring Service)

#### Land Cover Collections
- `clms-global-lc` - Global Land Cover at 100m resolution
- `clms-lcm-global-10m-yearly-v1` - Land Cover Mapping 10m
- `clms-tcd-pantropical-10m-yearly-v1` - Tree Cover Density
- `clms-lcfm-global-10m-yearly-v1` - Land Cover and Forest Monitoring

#### Bio-geophysical Parameters

**Soil Moisture:**
- `clms-ssm-europe-1km-daily-v1` - Soil Surface Moisture (Europe, 1km, daily)

**Snow Parameters:**
- `clms-sce-europe-500m-daily-v1` - Snow Cover Extent (Europe, 500m, daily)
- `clms-sce-northernhemisphere-1km-daily-v1` - Snow Cover Extent (N.Hemisphere, 1km, daily)
- `clms-swe-northernhemisphere-5km-daily-v2` - Snow Water Equivalent (N.Hemisphere, 5km, daily)

**Land Surface Temperature:**
- `clms-lst-global-1km-10daily-v2` - LST (Global, 1km, 10-daily)
- `clms-lst-global-1km-hourly-v2` - LST (Global, 1km, hourly)

**Vegetation Parameters:**
- `clms-ndvi-global-300m-10daily-v2` - Normalized Difference Vegetation Index
- `clms-fapar-global-300m-10daily-v2` - Fraction of Absorbed PAR
- `clms-fcover-global-300m-10daily-v2` - Fraction of Green Vegetation Cover
- `clms-lai-global-300m-10daily-v2` - Leaf Area Index
- `clms-gdmp-global-300m-10daily-v3` - Gross Dry Matter Productivity

**Water Parameters:**
- `clms-wb-global-300m-monthly-v2` - Water Bodies (Global, 300m, monthly)
- `clms-lwq-global-300m-daily-v1` - Lake Water Quality (Global, 300m, daily)
- `clms-rlie-global-1km-daily-v1` - River and Lake Ice Extent

**Fire Parameters:**
- `clms-ba-global-300m-monthly-v3` - Burned Areas (monthly)
- `clms-ba-global-300m-daily-v3` - Burned Areas (daily)

**Surface Parameters:**
- `clms-toc-global-300m-daily-v2` - Top-of-Canopy Reflectance

**Priority Areas:**
- `clms-hotspots-global-10m-v1` - Deforestation Hotspots

**European Collections (planned):**
- `clms-corine-land-cover-v2` - CORINE Land Cover
- `clms-urban-atlas-v2` - Urban Atlas
- `clms-coastal-zones-v1` - Coastal Zones
- `clms-riparian-zones-v1` - Riparian Zones

### Copernicus Contributing Missions (CCM)

#### Very High Resolution (VHR) Collections
- `VHR_IMAGE_2024`, `VHR_IMAGE_2021`, `VHR_IMAGE_2018`
- `VHR_IMAGE_2018_ENHANCED`, `VHR_IMAGE_2015`

#### High/Medium Resolution Collections
- `HR_IMAGE_2015` - High Resolution Imagery
- `MR_IMAGE_2015` - Medium Resolution Imagery
- `EUR_HR2_MULTITEMP` - Europe High Resolution Multi-temporal

#### Urban Atlas Collections
- `VHR1-2_Urban_Atlas_2012`
- `DAP_MG2b_01`, `DAP_MG2b_02` - Urban Atlas 2006, 2009

#### Specialized Collections
- `SAR_SEA_ICE` - SAR-based sea ice monitoring
- `DEM_VHR_2018` - Very High Resolution DEM

### Copernicus Services

#### CEMS (Emergency Management Service)
- `CEMS` - Rapid mapping for disasters, floods, fires, earthquakes

#### CMEMS (Marine Environment Monitoring Service)
- `CMEMS` - Ocean monitoring, sea surface temperature, currents, marine physics

#### CAMS (Atmosphere Monitoring Service)
- `CAMS` - Atmospheric composition, air quality, greenhouse gases, aerosols

## Historical Missions

### ENVISAT
- `ENVISAT` - European environmental satellite
  - **Instruments:** MERIS, ASAR, AATSR, MIPAS, GOMOS, SCIAMACHY, DORIS, RA2

### SMOS (Soil Moisture and Ocean Salinity)
- `SMOS` - L-band radiometer mission
  - **Processing Levels:** L1C, L2, L3, L4
  - **Instrument:** MIRAS radiometer

### TERRAAQUA (Terra and Aqua Satellites)
- `TERRAAQUA` - NASA Earth observation satellites
  - **Instruments:** MODIS, ASTER, MISR, MOPITT, CERES, AMSR-E, AIRS, AMSU-A, HSB

### SUOMI-NPP
- `SUOMI-NPP` - Suomi National Polar-orbiting Partnership
  - **Instruments:** VIIRS, CrIS, ATMS, OMPS, CERES-NPP

## Usage Examples

### User-Friendly Collection Names

The tool supports user-friendly aliases for major missions:

```python
# These all resolve to specific collection IDs:
"sentinel-1" → "sentinel-1-grd"
"sentinel-2" → "sentinel-2-l2a"
"landsat-8" → "landsat-8-l1"
"clms" → "clms-global-lc"
"cop-dem" → "cop-dem-glo-30-dged"
```

### Product Type Context

Many collections can be accessed using product type context:

```python
# Using product type with collection name:
collection="sentinel-5p", product_type="NO2" → "sentinel-5p-l2-no2-offl"
collection="sentinel-3", product_type="OL_1_EFR" → "sentinel-3-olci-1-efr-nrt"
```

## Data Characteristics

**Spatial Resolutions:** 10m - 5km depending on collection
**Temporal Frequencies:** Hourly, daily, 10-daily, monthly, quarterly, yearly
**Processing Levels:** Level-0 through Level-4
**Timeliness Modes:** NRT, NTC, STC, OFFL, NRTI, RPRO
**Data Formats:** NetCDF, GeoTIFF, SAFE, ZIP
**Geographic Coverage:** Global, European, specific regions

## Data Converters

The tool includes specialized converters for different data types:

- **Sentinel-1 Converter** - SAR data processing
- **Sentinel-3 Converter** - Ocean/Land/Atmosphere products
- **Sentinel-5P Converter** - Atmospheric trace gases
- **Sentinel-6 Converter** - Altimetry data
- **Landsat Converter** - Optical imagery
- **CLMS Converter** - Land monitoring products
- **COP-DEM Converter** - Digital elevation models
- **S2GLC Converter** - Land cover classification
- **Global Mosaics Converter** - Mosaic products

## Notes

- Some collections may have limited temporal coverage or geographic restrictions
- Product availability depends on satellite operational status and data processing schedules
- Historical missions have limited ongoing data production
- Processing levels and timeliness modes vary by mission and collection
- Some advanced products require specific processing baseline versions

For the most up-to-date list of available collections and their current status, consult the CDSE documentation or use the collection translation utilities in this tool.
