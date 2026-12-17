"""Global Mosaics metadata extraction utilities.

This module provides functionality to extract metadata from CDSE products
for Global Mosaics conversion.
"""

import re

from cdse_download.models.global_mosaics import (
    GlobalMosaicsCoordinateSystem,
    GlobalMosaicsMission,
    GlobalMosaicsMosaicType,
    GlobalMosaicsProcessingLevel,
    GlobalMosaicsProductType,
    GlobalMosaicsResolution,
    GlobalMosaicsTemporalFrequency,
)
from cdse_download.models.types import CDSEProduct


class GlobalMosaicsMetadataExtractor:
    """Extracts metadata from CDSE products for Global Mosaics."""

    def extract_mission(self, product: CDSEProduct) -> GlobalMosaicsMission:
        """Extract mission from product information."""
        product_title = getattr(product, "title", "").upper()
        product_type = getattr(product, "product_type", "").upper()
        platform = getattr(product, "platform", "").upper()

        text = f"{product_title} {product_type} {platform}"

        if any(
            x in text for x in ["SENTINEL-1", "SENTINEL_1", "S1", "SAR", "BACKSCATTER"]
        ):
            return GlobalMosaicsMission.SENTINEL_1
        if any(
            x in text
            for x in ["SENTINEL-2", "SENTINEL_2", "S2", "OPTICAL", "CLOUDLESS"]
        ):
            return GlobalMosaicsMission.SENTINEL_2
        if any(x in text for x in ["MULTISENSOR", "MULTI-SENSOR", "COMBINED"]):
            return GlobalMosaicsMission.MULTISENSOR

        # Default based on collection
        if hasattr(product, "collection"):
            collection = product.collection.upper()
            if "SENTINEL-1" in collection or "S1" in collection:
                return GlobalMosaicsMission.SENTINEL_1
            if "SENTINEL-2" in collection or "S2" in collection:
                return GlobalMosaicsMission.SENTINEL_2

        return GlobalMosaicsMission.MULTISENSOR

    def extract_temporal_frequency(
        self, product: CDSEProduct
    ) -> GlobalMosaicsTemporalFrequency:
        """Extract temporal frequency from product information."""
        product_title = getattr(product, "title", "").upper()
        product_type = getattr(product, "product_type", "").upper()

        text = f"{product_title} {product_type}"

        if any(x in text for x in ["MONTHLY", "MONTH", "1M", "M1"]):
            return GlobalMosaicsTemporalFrequency.MONTHLY
        if any(
            x in text for x in ["QUARTERLY", "QUARTER", "3M", "Q1", "Q2", "Q3", "Q4"]
        ):
            return GlobalMosaicsTemporalFrequency.QUARTERLY
        if any(
            x in text
            for x in ["SEASONAL", "SEASON", "SPRING", "SUMMER", "AUTUMN", "WINTER"]
        ):
            return GlobalMosaicsTemporalFrequency.SEASONAL

        # Default based on mission
        mission = self.extract_mission(product)
        if mission == GlobalMosaicsMission.SENTINEL_1:
            return GlobalMosaicsTemporalFrequency.MONTHLY
        if mission == GlobalMosaicsMission.SENTINEL_2:
            return GlobalMosaicsTemporalFrequency.QUARTERLY

        return GlobalMosaicsTemporalFrequency.MONTHLY

    def extract_global_mosaics_product_type(
        self, product: CDSEProduct
    ) -> GlobalMosaicsProductType:
        """Extract Global Mosaics product type from product information."""
        product_type = getattr(product, "product_type", "").upper()
        title = getattr(product, "title", "").upper()

        text = f"{product_type} {title}"

        # Sentinel-1 specific types
        if "S1_MOSAICS" in text:
            return GlobalMosaicsProductType.S1_MOSAICS
        if "S1_BACKSCATTER" in text:
            return GlobalMosaicsProductType.S1_BACKSCATTER
        if "S1_IW_MOSAICS" in text:
            return GlobalMosaicsProductType.S1_IW_MOSAICS
        if "S1_DH_MOSAICS" in text:
            return GlobalMosaicsProductType.S1_DH_MOSAICS
        if "BACKSCATTER_MOSAICS" in text:
            return GlobalMosaicsProductType.BACKSCATTER_MOSAICS
        if "SAR_MOSAICS" in text:
            return GlobalMosaicsProductType.SAR_MOSAICS
        if "MONTHLY_MOSAICS" in text:
            return GlobalMosaicsProductType.MONTHLY_MOSAICS

        # Sentinel-2 specific types
        if "S2_MOSAICS" in text:
            return GlobalMosaicsProductType.S2_MOSAICS
        if "S2_CLOUDLESS" in text:
            return GlobalMosaicsProductType.S2_CLOUDLESS
        if "CLOUDLESS_MOSAICS" in text:
            return GlobalMosaicsProductType.CLOUDLESS_MOSAICS
        if "OPTICAL_MOSAICS" in text:
            return GlobalMosaicsProductType.OPTICAL_MOSAICS
        if "QUARTERLY_MOSAICS" in text:
            return GlobalMosaicsProductType.QUARTERLY_MOSAICS

        # Generic types
        if "MOSAICS" in text:
            return GlobalMosaicsProductType.MOSAICS

        return GlobalMosaicsProductType.GLOBAL_MOSAICS

    def extract_processing_level(
        self, product: CDSEProduct
    ) -> GlobalMosaicsProcessingLevel:
        """Extract processing level from product information."""
        processing_level = getattr(product, "processing_level", "").upper()

        if processing_level in ["LEVEL3", "L3"]:
            return GlobalMosaicsProcessingLevel.LEVEL3

        # Default to LEVEL3 for analysis-ready mosaic products
        return GlobalMosaicsProcessingLevel.LEVEL3

    def extract_mosaic_type(self, product: CDSEProduct) -> GlobalMosaicsMosaicType:
        """Extract mosaic type from product information."""
        product_type = getattr(product, "product_type", "").upper()
        title = getattr(product, "title", "").upper()

        text = f"{product_type} {title}"

        # Sentinel-1 mosaic types
        if any(x in text for x in ["IW", "INTERFEROMETRIC", "WIDE"]):
            return GlobalMosaicsMosaicType.IW
        if any(x in text for x in ["DH", "DUAL", "HH", "HV"]):
            return GlobalMosaicsMosaicType.DH
        if any(x in text for x in ["BACKSCATTER", "SIGMA0"]):
            return GlobalMosaicsMosaicType.BACKSCATTER

        # Sentinel-2 mosaic types
        if any(x in text for x in ["CLOUDLESS", "CLOUD-FREE"]):
            return GlobalMosaicsMosaicType.CLOUDLESS
        if any(x in text for x in ["QUARTERLY", "QUARTER"]):
            return GlobalMosaicsMosaicType.QUARTERLY
        if any(x in text for x in ["OPTICAL", "MULTISPECTRAL"]):
            return GlobalMosaicsMosaicType.OPTICAL

        # Generic types
        if any(x in text for x in ["MONTHLY", "MONTH"]):
            return GlobalMosaicsMosaicType.MONTHLY
        if any(x in text for x in ["TERRAIN", "CORRECTED"]):
            return GlobalMosaicsMosaicType.TERRAIN_CORRECTED

        # Default based on mission
        mission = self.extract_mission(product)
        if mission == GlobalMosaicsMission.SENTINEL_1:
            return GlobalMosaicsMosaicType.BACKSCATTER
        if mission == GlobalMosaicsMission.SENTINEL_2:
            return GlobalMosaicsMosaicType.CLOUDLESS

        return GlobalMosaicsMosaicType.MONTHLY

    def extract_spatial_resolution(
        self, product: CDSEProduct
    ) -> GlobalMosaicsResolution:
        """Extract spatial resolution from product information."""
        title = getattr(product, "title", "").upper()
        product_type = getattr(product, "product_type", "").upper()

        text = f"{title} {product_type}"

        if any(x in text for x in ["10M", "10-M", "10_M", "10 M"]):
            return GlobalMosaicsResolution.RES_10M
        if any(x in text for x in ["20M", "20-M", "20_M", "20 M"]):
            return GlobalMosaicsResolution.RES_20M
        if any(x in text for x in ["100M", "100-M", "100_M", "100 M"]):
            return GlobalMosaicsResolution.RES_100M

        # Default based on mission
        mission = self.extract_mission(product)
        if mission == GlobalMosaicsMission.SENTINEL_1:
            return GlobalMosaicsResolution.RES_20M  # Sentinel-1 native
        if mission == GlobalMosaicsMission.SENTINEL_2:
            return GlobalMosaicsResolution.RES_10M  # Sentinel-2 native

        return GlobalMosaicsResolution.RES_20M

    def extract_coordinate_system(
        self, product: CDSEProduct
    ) -> GlobalMosaicsCoordinateSystem:
        """Extract coordinate system from product information."""
        # Try to extract from product metadata
        if hasattr(product, "crs") and product.crs:
            crs_str = str(product.crs).upper()
            if "4326" in crs_str:
                return GlobalMosaicsCoordinateSystem.EPSG_4326
            if "3857" in crs_str:
                return GlobalMosaicsCoordinateSystem.EPSG_3857
            if "UTM" in crs_str:
                return GlobalMosaicsCoordinateSystem.UTM

        # Check title for coordinate system hints
        title = getattr(product, "title", "").upper()
        if any(x in title for x in ["WGS84", "4326", "GEOGRAPHIC"]):
            return GlobalMosaicsCoordinateSystem.EPSG_4326
        if any(x in title for x in ["MERCATOR", "3857", "WEB"]):
            return GlobalMosaicsCoordinateSystem.EPSG_3857
        if any(x in title for x in ["UTM", "UNIVERSAL"]):
            return GlobalMosaicsCoordinateSystem.UTM

        # Default to WGS84 Geographic for global mosaics
        return GlobalMosaicsCoordinateSystem.EPSG_4326

    def extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        if product is None:
            return "COG"  # Default format

        # Check product type for format indicators
        product_type = getattr(product, "product_type", "").upper()

        if "COG" in product_type:
            return "COG"
        if "GEOTIFF" in product_type or "TIFF" in product_type:
            return "GeoTIFF"

        # Check title for format indicators
        if product.title:
            title_upper = product.title.upper()
            if "COG" in title_upper:
                return "COG"
            if "GEOTIFF" in title_upper or "TIFF" in title_upper:
                return "GeoTIFF"

        # Default to COG for Global Mosaics products (they're typically already COG)
        return "COG"

    def extract_version(self, product: CDSEProduct) -> str:
        """Extract version from product information."""
        title = getattr(product, "title", "")

        version_match = re.search(r"v(\d+\.?\d*)", title, re.IGNORECASE)
        if version_match:
            return version_match.group(1)

        # Default version
        return "1.0"

    def extract_processing_algorithm(self, product: CDSEProduct) -> str | None:
        """Extract processing algorithm from product information."""
        title = getattr(product, "title", "").upper()
        product_type = getattr(product, "product_type", "").upper()

        text = f"{title} {product_type}"

        if any(x in text for x in ["MEDIAN", "COMPOSITE"]):
            return "Median composite"
        if any(x in text for x in ["MEAN", "AVERAGE"]):
            return "Mean composite"
        if any(x in text for x in ["CLOUDLESS", "CLOUD-FREE"]):
            return "Cloudless compositing"
        if any(x in text for x in ["TERRAIN", "CORRECTED"]):
            return "Terrain correction"

        return None

    def extract_cloud_threshold(self, product: CDSEProduct) -> float | None:
        """Extract cloud coverage threshold from product information."""
        title = getattr(product, "title", "").upper()

        # Look for cloud threshold patterns
        cloud_match = re.search(r"CLOUD[_-]?(\d+)", title)
        if cloud_match:
            return float(cloud_match.group(1))

        # Default threshold for cloudless products
        if "CLOUDLESS" in title:
            return 5.0  # Common threshold for cloudless products

        return None

    def extract_platform(self, product: CDSEProduct) -> str:
        """Extract platform from product information."""
        platform = getattr(product, "platform", "")

        if platform:
            return platform

        # Default based on mission
        mission = self.extract_mission(product)
        if mission == GlobalMosaicsMission.SENTINEL_1:
            return "SENTINEL-1"
        if mission == GlobalMosaicsMission.SENTINEL_2:
            return "SENTINEL-2"

        return "MULTISENSOR"

    def extract_instrument(self, product: CDSEProduct) -> str:
        """Extract instrument from product information."""
        instrument = getattr(product, "instrument", "")

        if instrument:
            return instrument

        # Default based on mission
        mission = self.extract_mission(product)
        if mission == GlobalMosaicsMission.SENTINEL_1:
            return "SAR"
        if mission == GlobalMosaicsMission.SENTINEL_2:
            return "MSI"

        return "MULTISENSOR"

    def extract_keywords(self, product: CDSEProduct) -> list[str]:
        """Extract keywords from product information."""
        keywords = []

        # Add mission-specific keywords
        mission = self.extract_mission(product)
        if mission == GlobalMosaicsMission.SENTINEL_1:
            keywords.extend(["SAR", "backscatter", "radar", "terrain-corrected"])
        elif mission == GlobalMosaicsMission.SENTINEL_2:
            keywords.extend(["optical", "multispectral", "cloudless", "composite"])

        # Add temporal keywords
        temporal_freq = self.extract_temporal_frequency(product)
        keywords.append(temporal_freq.value)

        # Add processing keywords
        keywords.extend(["global", "mosaic", "analysis-ready", "COG"])

        return keywords
