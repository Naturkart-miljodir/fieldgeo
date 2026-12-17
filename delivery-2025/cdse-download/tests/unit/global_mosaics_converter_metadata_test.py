"""Metadata extraction tests for Global Mosaics converter.

Tests for extracting various metadata types from Global Mosaics products.
"""

from cdse_download.conversion.global_mosaics_converter import GlobalMosaicsConverter
from cdse_download.models.global_mosaics import (
    GlobalMosaicsBand,
    GlobalMosaicsCoordinateSystem,
    GlobalMosaicsDataFormat,
    GlobalMosaicsMission,
    GlobalMosaicsMetadata,
    GlobalMosaicsMosaicType,
    GlobalMosaicsProcessingLevel,
    GlobalMosaicsProductType,
    GlobalMosaicsResolution,
    GlobalMosaicsTemporalFrequency,
)

from tests.unit.global_mosaics_converter_fixtures_test import (
    conversion_options,
    mock_s1_backscatter_file,
    mock_s2_cloudless_file,
    sample_s1_monthly_product,
    sample_s2_quarterly_product,
)


class TestGlobalMosaicsConverterMetadata:
    """Test metadata extraction functionality of GlobalMosaicsConverter."""

    def test_detect_global_mosaics_metadata_s1(
        self,
        conversion_options,
        sample_s1_monthly_product,
        mock_s1_backscatter_file,
    ):
        """Test Global Mosaics metadata detection for Sentinel-1 product."""
        converter = GlobalMosaicsConverter(conversion_options)

        metadata = converter._detect_global_mosaics_metadata(
            mock_s1_backscatter_file, sample_s1_monthly_product
        )

        assert metadata.mission == GlobalMosaicsMission.SENTINEL_1
        assert metadata.temporal_frequency == GlobalMosaicsTemporalFrequency.MONTHLY
        assert metadata.product_type == GlobalMosaicsProductType.S1_BACKSCATTER
        assert metadata.mosaic_type == GlobalMosaicsMosaicType.BACKSCATTER
        assert metadata.spatial_resolution == GlobalMosaicsResolution.RES_20M
        assert metadata.coordinate_system == GlobalMosaicsCoordinateSystem.EPSG_4326
        assert metadata.data_format == GlobalMosaicsDataFormat.COG
        assert metadata.platform == "SENTINEL-1"
        assert metadata.instrument == "SAR"
        assert metadata.terrain_correction_applied is True
        assert len(metadata.bands) > 0

    def test_detect_global_mosaics_metadata_s2(
        self,
        conversion_options,
        sample_s2_quarterly_product,
        mock_s2_cloudless_file,
    ):
        """Test Global Mosaics metadata detection for Sentinel-2 product."""
        converter = GlobalMosaicsConverter(conversion_options)

        metadata = converter._detect_global_mosaics_metadata(
            mock_s2_cloudless_file, sample_s2_quarterly_product
        )

        assert metadata.mission == GlobalMosaicsMission.SENTINEL_2
        assert metadata.temporal_frequency == GlobalMosaicsTemporalFrequency.QUARTERLY
        assert metadata.product_type == GlobalMosaicsProductType.S2_CLOUDLESS
        assert metadata.mosaic_type == GlobalMosaicsMosaicType.CLOUDLESS
        assert metadata.spatial_resolution == GlobalMosaicsResolution.RES_10M
        assert metadata.coordinate_system == GlobalMosaicsCoordinateSystem.EPSG_4326
        assert metadata.data_format == GlobalMosaicsDataFormat.COG
        assert metadata.platform == "SENTINEL-2"
        assert metadata.instrument == "MSI"
        assert len(metadata.bands) > 0

    def test_detect_bands_s1(self, conversion_options, mock_s1_backscatter_file):
        """Test band detection for Sentinel-1 data."""
        converter = GlobalMosaicsConverter(conversion_options)

        bands = converter._detect_bands(
            mock_s1_backscatter_file, GlobalMosaicsMission.SENTINEL_1
        )

        assert len(bands) > 0
        assert any(
            band in [GlobalMosaicsBand.VV, GlobalMosaicsBand.VH] for band in bands
        )

    def test_detect_bands_s2(self, conversion_options, mock_s2_cloudless_file):
        """Test band detection for Sentinel-2 data."""
        converter = GlobalMosaicsConverter(conversion_options)

        bands = converter._detect_bands(
            mock_s2_cloudless_file, GlobalMosaicsMission.SENTINEL_2
        )

        assert len(bands) > 0
        expected_bands = [
            GlobalMosaicsBand.B02,
            GlobalMosaicsBand.B03,
            GlobalMosaicsBand.B04,
            GlobalMosaicsBand.B08,
        ]
        assert any(band in expected_bands for band in bands)

    def test_get_band_description(self, conversion_options):
        """Test band description retrieval."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test Sentinel-1 band descriptions
        vv_desc = converter._get_band_description(GlobalMosaicsBand.VV)
        assert "VV polarization" in vv_desc
        assert "backscatter" in vv_desc

        vh_desc = converter._get_band_description(GlobalMosaicsBand.VH)
        assert "VH polarization" in vh_desc
        assert "backscatter" in vh_desc

        # Test Sentinel-2 band descriptions
        b02_desc = converter._get_band_description(GlobalMosaicsBand.B02)
        assert "Blue band" in b02_desc
        assert "490nm" in b02_desc

        b08_desc = converter._get_band_description(GlobalMosaicsBand.B08)
        assert "Near Infrared" in b08_desc
        assert "842nm" in b08_desc

        obs_desc = converter._get_band_description(GlobalMosaicsBand.OBSERVATIONS)
        assert "observations" in obs_desc.lower()

    def test_create_global_mosaics_geotiff_tags(
        self, conversion_options, sample_s1_monthly_product
    ):
        """Test Global Mosaics GeoTIFF tags creation."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Create mock metadata
        gm_metadata = GlobalMosaicsMetadata(
            mission=GlobalMosaicsMission.SENTINEL_1,
            temporal_frequency=GlobalMosaicsTemporalFrequency.MONTHLY,
            product_type=GlobalMosaicsProductType.S1_BACKSCATTER,
            processing_level=GlobalMosaicsProcessingLevel.LEVEL3,
            mosaic_type=GlobalMosaicsMosaicType.BACKSCATTER,
            spatial_resolution=GlobalMosaicsResolution.RES_20M,
            coordinate_system=GlobalMosaicsCoordinateSystem.EPSG_4326,
            data_format=GlobalMosaicsDataFormat.COG,
            version="1.0",
            bands=[GlobalMosaicsBand.VV, GlobalMosaicsBand.VH],
            terrain_correction_applied=True,
        )

        tags = converter._create_global_mosaics_geotiff_tags(
            sample_s1_monthly_product, gm_metadata
        )

        assert "PRODUCT_ID" in tags
        assert "GM_MISSION" in tags
        assert "GM_TEMPORAL_FREQUENCY" in tags
        assert "GM_SPATIAL_RESOLUTION" in tags
        assert "GM_MOSAIC_TYPE" in tags
        assert "BANDS" in tags
        assert "DATA_TYPE" in tags
        assert "TERRAIN_CORRECTION" in tags
        assert tags["GM_MISSION"] == "sentinel-1"
        assert tags["GM_TEMPORAL_FREQUENCY"] == "monthly"
        assert tags["GM_SPATIAL_RESOLUTION"] == "20m"
        assert tags["GM_MOSAIC_TYPE"] == "backscatter"
        assert tags["DATA_TYPE"] == "Global Mosaic"
        assert tags["TERRAIN_CORRECTION"] == "True"

    def test_generate_mosaic_metadata(self, conversion_options):
        """Test mosaic metadata generation."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Create mock metadata
        gm_metadata = GlobalMosaicsMetadata(
            mission=GlobalMosaicsMission.SENTINEL_1,
            temporal_frequency=GlobalMosaicsTemporalFrequency.MONTHLY,
            product_type=GlobalMosaicsProductType.S1_BACKSCATTER,
            processing_level=GlobalMosaicsProcessingLevel.LEVEL3,
            mosaic_type=GlobalMosaicsMosaicType.BACKSCATTER,
            spatial_resolution=GlobalMosaicsResolution.RES_20M,
            coordinate_system=GlobalMosaicsCoordinateSystem.EPSG_4326,
            data_format=GlobalMosaicsDataFormat.COG,
            version="1.0",
            processing_algorithm="Median composite",
            observation_count=15,
            terrain_correction_applied=True,
            keywords=["SAR", "backscatter", "monthly"],
        )

        mosaic_metadata = converter._generate_mosaic_metadata(gm_metadata)

        assert "mission" in mosaic_metadata
        assert "mosaic_type" in mosaic_metadata
        assert "temporal_frequency" in mosaic_metadata
        assert "spatial_resolution" in mosaic_metadata
        assert "data_format" in mosaic_metadata
        assert "version" in mosaic_metadata
        assert "terrain_correction_applied" in mosaic_metadata
        assert "processing_algorithm" in mosaic_metadata
        assert "observation_count" in mosaic_metadata
        assert "keywords" in mosaic_metadata
        assert mosaic_metadata["mission"] == "sentinel-1"
        assert mosaic_metadata["temporal_frequency"] == "monthly"
        assert mosaic_metadata["processing_algorithm"] == "Median composite"
        assert mosaic_metadata["observation_count"] == 15
        assert mosaic_metadata["terrain_correction_applied"] is True

    def test_generate_bands_metadata_s1(self, conversion_options):
        """Test bands metadata generation for Sentinel-1."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Create mock metadata
        gm_metadata = GlobalMosaicsMetadata(
            mission=GlobalMosaicsMission.SENTINEL_1,
            temporal_frequency=GlobalMosaicsTemporalFrequency.MONTHLY,
            product_type=GlobalMosaicsProductType.S1_BACKSCATTER,
            processing_level=GlobalMosaicsProcessingLevel.LEVEL3,
            mosaic_type=GlobalMosaicsMosaicType.BACKSCATTER,
            spatial_resolution=GlobalMosaicsResolution.RES_20M,
            coordinate_system=GlobalMosaicsCoordinateSystem.EPSG_4326,
            data_format=GlobalMosaicsDataFormat.COG,
            version="1.0",
            bands=[GlobalMosaicsBand.VV, GlobalMosaicsBand.VH],
        )

        bands_metadata = converter._generate_bands_metadata(gm_metadata)

        assert "band_count" in bands_metadata
        assert "bands" in bands_metadata
        assert "data_type" in bands_metadata
        assert "units" in bands_metadata
        assert "polarizations" in bands_metadata
        assert bands_metadata["band_count"] == 2
        assert bands_metadata["data_type"] == "Radar backscatter"
        assert bands_metadata["units"] == "dB"
        assert "VV" in bands_metadata["polarizations"]
        assert "VH" in bands_metadata["polarizations"]

    def test_generate_bands_metadata_s2(self, conversion_options):
        """Test bands metadata generation for Sentinel-2."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Create mock metadata
        gm_metadata = GlobalMosaicsMetadata(
            mission=GlobalMosaicsMission.SENTINEL_2,
            temporal_frequency=GlobalMosaicsTemporalFrequency.QUARTERLY,
            product_type=GlobalMosaicsProductType.S2_CLOUDLESS,
            processing_level=GlobalMosaicsProcessingLevel.LEVEL3,
            mosaic_type=GlobalMosaicsMosaicType.CLOUDLESS,
            spatial_resolution=GlobalMosaicsResolution.RES_10M,
            coordinate_system=GlobalMosaicsCoordinateSystem.EPSG_4326,
            data_format=GlobalMosaicsDataFormat.COG,
            version="1.0",
            bands=[
                GlobalMosaicsBand.B02,
                GlobalMosaicsBand.B03,
                GlobalMosaicsBand.B04,
                GlobalMosaicsBand.B08,
            ],
        )

        bands_metadata = converter._generate_bands_metadata(gm_metadata)

        assert "band_count" in bands_metadata
        assert "bands" in bands_metadata
        assert "data_type" in bands_metadata
        assert "units" in bands_metadata
        assert "spectral_bands" in bands_metadata
        assert bands_metadata["band_count"] == 4
        assert bands_metadata["data_type"] == "Optical reflectance"
        assert bands_metadata["units"] == "Digital Numbers"
        assert "B02" in bands_metadata["spectral_bands"]
        assert "B08" in bands_metadata["spectral_bands"]

    def test_generate_temporal_metadata(self, conversion_options):
        """Test temporal metadata generation."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Create mock metadata
        gm_metadata = GlobalMosaicsMetadata(
            mission=GlobalMosaicsMission.SENTINEL_1,
            temporal_frequency=GlobalMosaicsTemporalFrequency.MONTHLY,
            product_type=GlobalMosaicsProductType.S1_BACKSCATTER,
            processing_level=GlobalMosaicsProcessingLevel.LEVEL3,
            mosaic_type=GlobalMosaicsMosaicType.BACKSCATTER,
            spatial_resolution=GlobalMosaicsResolution.RES_20M,
            coordinate_system=GlobalMosaicsCoordinateSystem.EPSG_4326,
            data_format=GlobalMosaicsDataFormat.COG,
            version="1.0",
        )

        temporal_metadata = converter._generate_temporal_metadata(gm_metadata)

        assert "temporal_frequency" in temporal_metadata
        assert "composite_type" in temporal_metadata
        assert "composite_period" in temporal_metadata
        assert "update_frequency" in temporal_metadata
        assert temporal_metadata["temporal_frequency"] == "monthly"
        assert temporal_metadata["composite_type"] == "backscatter"
        assert temporal_metadata["composite_period"] == "1 month"
        assert temporal_metadata["update_frequency"] == "Monthly"

    def test_generate_quality_metadata(self, conversion_options):
        """Test quality metadata generation."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Create mock metadata
        gm_metadata = GlobalMosaicsMetadata(
            mission=GlobalMosaicsMission.SENTINEL_1,
            temporal_frequency=GlobalMosaicsTemporalFrequency.MONTHLY,
            product_type=GlobalMosaicsProductType.S1_BACKSCATTER,
            processing_level=GlobalMosaicsProcessingLevel.LEVEL3,
            mosaic_type=GlobalMosaicsMosaicType.BACKSCATTER,
            spatial_resolution=GlobalMosaicsResolution.RES_20M,
            coordinate_system=GlobalMosaicsCoordinateSystem.EPSG_4326,
            data_format=GlobalMosaicsDataFormat.COG,
            version="1.0",
            platform="SENTINEL-1",
            instrument="SAR",
            processing_algorithm="Median composite",
            observation_count=15,
            terrain_correction_applied=True,
        )

        quality_metadata = converter._generate_quality_metadata(gm_metadata)

        assert "processing_level" in quality_metadata
        assert "data_source" in quality_metadata
        assert "spatial_resolution" in quality_metadata
        assert "temporal_frequency" in quality_metadata
        assert "terrain_correction_applied" in quality_metadata
        assert "format_compliance" in quality_metadata
        assert "processing_algorithm" in quality_metadata
        assert "observation_count" in quality_metadata
        assert "radiometric_accuracy" in quality_metadata
        assert "geometric_accuracy" in quality_metadata

        # Check Sentinel-1 specific quality info
        assert quality_metadata["data_source"] == "SENTINEL-1 SAR"
        assert quality_metadata["radiometric_accuracy"] == "±1 dB"
        assert quality_metadata["geometric_accuracy"] == "±5 m"
        assert quality_metadata["terrain_correction_applied"] is True

        # Check format compliance
        format_compliance = quality_metadata["format_compliance"]
        assert format_compliance["cog_compliant"] is True
        assert format_compliance["tiled"] is True
        assert format_compliance["overviews"] is True
        assert format_compliance["multi_band_preserved"] is True
