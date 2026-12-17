"""
WEKEO utilities module.

This module contains utility functions for processing WEKEO queries
and estimating dataset sizes.
"""

import json
from typing import Any
from datetime import datetime
from loguru import logger


def process_wekeo_query(
    wekeo_choices: str,
    bbox: list[float] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Process WEKEO query choices and create a proper API query."""
    try:
        # Replace template variables in the wekeo_choices string
        processed_choices = wekeo_choices

        # Replace bounding box variables if provided
        if bbox and len(bbox) == 4:
            processed_choices = processed_choices.replace("@xmin", str(bbox[0]))
            processed_choices = processed_choices.replace("@ymin", str(bbox[1]))
            processed_choices = processed_choices.replace("@xmax", str(bbox[2]))
            processed_choices = processed_choices.replace("@ymax", str(bbox[3]))

        # Replace date variables if provided
        if start_date:
            processed_choices = processed_choices.replace("@startdate", start_date)
        if end_date:
            processed_choices = processed_choices.replace("@enddate", end_date)

        # Parse the processed JSON string
        choices = json.loads(processed_choices)

        # Convert to the correct WEKEO API format
        query = {"dataset_id": choices.get("datasetId")}

        # Add string choice values as top-level parameters
        for choice in choices.get("stringChoiceValues", []):
            if isinstance(choice, dict):
                name = choice.get("name")
                value = choice.get("value")
                if name and value:
                    query[name] = value

        # Add bounding box values
        for bbox_choice in choices.get("boundingBoxValues", []):
            if isinstance(bbox_choice, dict) and "bbox" in bbox_choice:
                query["bbox"] = bbox_choice["bbox"]

        # Add date range values
        for date_choice in choices.get("dateRangeSelectValues", []):
            if isinstance(date_choice, dict):
                if "start" in date_choice:
                    query["start"] = f"{date_choice['start']}T00:00:00.000Z"
                if "end" in date_choice:
                    query["end"] = f"{date_choice['end']}T23:59:59.999Z"

        # Add pagination parameters
        query["itemsPerPage"] = 100
        query["startIndex"] = 0

        return query

    except Exception as e:
        logger.error(f"Error processing WEKEO query: {e}")
        raise ValueError(f"Invalid wekeo_choices format: {e}")


def estimate_dataset_size(
    wekeo_choices: str,
    bbox: list[float] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> int:
    """
    Estimate the size of a WEKEO dataset based on query parameters.

    Args:
        wekeo_choices: JSON string with WEKEO query parameters
        bbox: Bounding box [xmin, ymin, xmax, ymax]
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Returns:
        Estimated size in bytes
    """
    try:
        # Parse the wekeo_choices to understand the dataset
        choices = json.loads(wekeo_choices)
        dataset_id = choices.get("datasetId", "")

        # Base estimates for different HR-VPP datasets (in MB per year for full Europe)
        base_estimates = {
            "EO:CLMS:DAT:HRVPP_VI_QFLAG2_10M": 800,  # Quality flags
            "EO:CLMS:DAT:HRVPP_VI_PPI_10M": 1200,  # Plant Phenology Index
            "EO:CLMS:DAT:HRVPP_VI_FAPAR_10M": 1000,  # Fraction of Absorbed PAR
            "EO:CLMS:DAT:HRVPP_VI_LAI_10M": 1000,  # Leaf Area Index
            "EO:CLMS:DAT:HRVPP_VI_FCOVER_10M": 1000,  # Fraction of green vegetation cover
            "EO:CLMS:DAT:HRVPP_ST_TPROD_10M": 1500,  # Total productivity
            "EO:CLMS:DAT:HRVPP_ST_LSOS_10M": 600,  # Length of growing season
            "EO:CLMS:DAT:HRVPP_ST_SPROD_10M": 1200,  # Seasonal productivity
            "EO:CLMS:DAT:HRVPP_ST_MAXD_10M": 400,  # Maximum value date
            "EO:CLMS:DAT:HRVPP_ST_AMPL_10M": 800,  # Amplitude value
            "EO:CLMS:DAT:HRVPP_ST_MAXV_10M": 500,  # Maximum value (Season Maximum)
            "EO:CLMS:DAT:HRVPP_ST_MINV_10M": 500,  # Minimum value
            "EO:CLMS:DAT:HRVPP_ST_EOSD_10M": 400,  # End of season date
            "EO:CLMS:DAT:HRVPP_ST_SOSD_10M": 400,  # Start of season date
        }

        # Get base estimate for this dataset type
        base_size_mb = base_estimates.get(dataset_id, 1000)  # Default 1GB

        # Calculate area factor based on bounding box
        area_factor = 1.0
        if bbox and len(bbox) == 4:
            # Calculate area of requested bbox
            bbox_area = abs(bbox[2] - bbox[0]) * abs(bbox[3] - bbox[1])
            # Europe reference area (approximate)
            europe_area = 55 * 37  # degrees lat/lon
            area_factor = bbox_area / europe_area
            area_factor = max(
                0.001, min(1.0, area_factor)
            )  # Clamp between 0.1% and 100%

        # Calculate temporal factor
        temporal_factor = 1.0
        if start_date and end_date:
            try:
                start = datetime.strptime(start_date, "%Y-%m-%d")
                end = datetime.strptime(end_date, "%Y-%m-%d")

                # Calculate number of years
                years = (end - start).days / 365.25
                temporal_factor = max(0.1, years)  # Minimum 10% of year
            except Exception:
                logger.debug("Could not parse dates for size estimation")

        # For seasonal datasets, check if we're requesting specific seasons
        season_factor = 1.0
        for choice in choices.get("stringChoiceValues", []):
            if isinstance(choice, dict) and choice.get("name") == "season":
                # If specific season is selected, size is reduced
                season_factor = 0.5
                break

        # Calculate final estimate
        estimated_size_mb = base_size_mb * area_factor * temporal_factor * season_factor

        # Convert to bytes
        estimated_size_bytes = int(estimated_size_mb * 1024 * 1024)

        logger.debug(
            f"WEKEO size estimate for {dataset_id}: {estimated_size_mb:.1f} MB "
            f"(area={area_factor:.3f}, temporal={temporal_factor:.2f}, season={season_factor:.2f})"
        )

        return estimated_size_bytes

    except Exception as e:
        logger.debug(f"Error estimating WEKEO dataset size: {e}")
        # Return default estimate of 500MB
        return 500 * 1024 * 1024
