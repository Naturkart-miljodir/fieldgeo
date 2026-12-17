# STAC Sources

This document lists various STAC (SpatioTemporal Asset Catalog) endpoints for remote sensing data, categorized by access type.

## Open Access

These endpoints are freely accessible without any authentication.

| Provider                      | STAC API Endpoint                                                        | Description                                                         | Documentation                                                                               |
| ----------------------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| **AWS Open Data**             | Multiple endpoints                                                       | Hosts a variety of open datasets, many with STAC metadata           | [Registry](https://registry.opendata.aws/)                                                  |
| **Capella Space Open Data**   | `https://capella-open-data.s3.us-west-2.amazonaws.com/stac/catalog.json` | Open SAR data from Capella Space (~1000 collections)                | [Catalog](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/catalog.json)           |
| **NASA CMR STAC**             | `https://cmr.earthdata.nasa.gov/stac/`                                   | STAC interface to NASA's Common Metadata Repository (65+ providers) | [API Root](https://cmr.earthdata.nasa.gov/stac/)                                            |
| **USGS Landsat Collection 2** | `https://landsatlook.usgs.gov/stac-server`                               | Landsat Collection 2 data via STAC API                              | [Documentation](https://www.usgs.gov/core-science-systems/nli/landsat/landsat-collection-2) |
| **Digital Earth Africa**      | `https://explorer.digitalearth.africa/stac`                              | STAC endpoint for Digital Earth Africa satellite data               | [STAC API](https://explorer.digitalearth.africa/stac)                                       |
| **Maxar Open Data**           | `https://maxar-opendata.s3.amazonaws.com/events/catalog.json`            | Maxar's open data catalog for disaster response (50+ events)        | [Open Data Program](https://www.maxar.com/open-data)                                        |
| **Google Earth Engine**       | `https://earthengine-stac.storage.googleapis.com/catalog/catalog.json`   | Static STAC catalog of Google Earth Engine datasets                 | [Dataset Catalog](https://developers.google.com/earth-engine/datasets/catalog/)             |
| **GEODES/CNES**               | Contact provider                                                         | French Earth Observation data portal                                | [Portal](http://geodes.cnes.fr/)                                                            |

## Free with Login

These endpoints require registration and authentication, but are free to use.

| Provider                            | STAC API Endpoint                                | Description                                           | Documentation                                                                   |
| ----------------------------------- | ------------------------------------------------ | ----------------------------------------------------- | ------------------------------------------------------------------------------- |
| **Copernicus Data Space Ecosystem** | `https://catalogue.dataspace.copernicus.eu/stac` | Access to Copernicus data (Sentinel satellites, etc.) | [OData API Docs](https://documentation.dataspace.copernicus.eu/APIs/OData.html) |
| **Element 84 Earth Search**         | `https://earth-search.aws.element84.com/v1/`     | Sentinel-2, Landsat, and other Earth observation data | [Documentation](https://element84.com/earth-search/)                            |

## Paid

These endpoints provide access to commercial data and require payment.

| Provider            | STAC API Endpoint                 | Description                                     | Documentation                                                   |
| ------------------- | --------------------------------- | ----------------------------------------------- | --------------------------------------------------------------- |
| **Planet Labs**     | `https://api.planet.com/data/v1/` | High-resolution satellite imagery and analytics | [API Documentation](https://docs.planet.com/develop/apis/data/) |
| **Airbus OneAtlas** | Contact provider                  | High-resolution satellite imagery from Airbus   | [Developer Portal](https://www.geoapi-airbusds.com/)            |

______________________________________________________________________
