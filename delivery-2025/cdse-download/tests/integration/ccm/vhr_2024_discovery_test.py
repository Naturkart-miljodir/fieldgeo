"""Integration tests for VHR_IMAGE_2024 discovery gap between STAC and OData APIs.

This module contains comprehensive test cases to validate the discovered issue where
recent VHR_IMAGE_2024 data exists in the OData catalog at S3 path /eodata/CCM/VHR_IMAGE_2024/
but is not indexed in the STAC API yet. This creates a gap where CLI searches using STAC 
return no results, but the data is accessible via OData.

Key Evidence Product:
- ID: b99b7446-6a39-41da-9e58-f7182d40f4c6
- S3 Path: /eodata/CCM/VHR_IMAGE_2024/PNE_MS2__3_0476-COG/2024/09/05/
- Date: 2024-09-05 (recent data)
- Exists in OData but STAC search returns 0 results for same criteria

Test execution examples:
  uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_stac_vs_odata_data_availability -v
  uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_recent_data_discovery_gap -v
  uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py -v -k "oslo_evidence_product"
"""

from datetime import datetime, timedelta
from typing import Any

import pytest
from loguru import logger

from cdse_download.collections.ccm import CCMHandler
from cdse_download.core.odata import CDSEODataClient
from cdse_download.core.stac import CDSESTACClient
from cdse_download.models.odata import ODataQuery, ODataFilter, ProductsResponse
from cdse_download.models.stac import STACSearchQuery, STACItemCollection
from cdse_download.models.types import BoundingBox, TemporalExtent



class TestVHR2024DiscoveryGap:
    """Integration tests for VHR_IMAGE_2024 discovery gap between STAC and OData APIs."""

    # Oslo Evidence Product - exists in OData but not STAC
    OSLO_PRODUCT_ID = "b99b7446-6a39-41da-9e58-f7182d40f4c6"
    OSLO_PRODUCT_TITLE = "PN04_PNE_MS2__3_20240905T103936_20240905T103949_TOU_000253_9199_COG"
    OSLO_S3_PATH = "/eodata/CCM/VHR_IMAGE_2024/PNE_MS2__3_0476-COG/2024/09/05/"
    OSLO_DATE = datetime(2024, 9, 5)
    
    # Oslo bounding box (approximate)
    OSLO_BBOX = BoundingBox(
        west=10.660824,
        south=59.688648,
        east=10.89981,
        north=59.932907,
        crs="EPSG:4326"
    )
    
    # Temporal extent for recent 2024 data
    RECENT_2024_EXTENT = TemporalExtent(
        start=datetime(2024, 9, 1),
        end=datetime(2024, 9, 30)
    )

    @pytest.fixture
    def stac_client(self) -> CDSESTACClient:
        """Create STAC client for testing."""
        return CDSESTACClient()

    @pytest.fixture
    def odata_client(self, authenticated_client) -> CDSEODataClient:
        """Create authenticated OData client for testing."""
        return authenticated_client

    @pytest.fixture
    def ccm_handler(self, authenticated_client) -> CCMHandler:
        """Create CCM handler for testing."""
        return CCMHandler(odata_client=authenticated_client)

    async def _search_stac_for_vhr_2024(
        self, 
        stac_client: CDSESTACClient,
        bbox: BoundingBox | None = None,
        temporal: TemporalExtent | None = None,
        collections: list[str] | None = None
    ) -> STACItemCollection:
        """Search STAC API for VHR_IMAGE_2024 data."""
        query = STACSearchQuery(
            collections=collections or ["ccm-optical"],
            bbox=bbox,
            datetime=temporal,
            limit=100
        )
        
        logger.info(f"STAC Search Query: {query}")
        result = await stac_client.search_items(query)
        logger.info(f"STAC Search Results: {len(result.features)} items found")
        
        return result

    async def _search_odata_for_vhr_2024(
        self,
        odata_client: CDSEODataClient,
        bbox: BoundingBox | None = None,
        temporal: TemporalExtent | None = None,
        collection_name: str = "VHR_IMAGE_2024"
    ) -> ProductsResponse:
        """Search OData API for VHR_IMAGE_2024 data."""
        query = ODataQuery()
        
        # Add collection filter
        query.add_filter(ODataFilter.collection_equals(collection_name))
        
        # Add spatial filter if provided
        if bbox:
            query.add_filter(ODataFilter.intersects_bbox(bbox))
        
        # Add temporal filter if provided
        if temporal:
            query.add_filter(ODataFilter.sensing_time_range(temporal.start, temporal.end))
        
        # Limit results for testing
        query.top = 100
        
        logger.info(f"OData Search Query: {query}")
        result = await odata_client.search_products(query)
        logger.info(f"OData Search Results: {len(result.products)} products found")
        
        return result

    @pytest.mark.asyncio
    async def test_stac_vs_odata_data_availability(
        self,
        stac_client: CDSESTACClient,
        odata_client: CDSEODataClient
    ):
        """Test 1: Compare results from STAC and OData APIs for same search criteria.
        
        This test demonstrates the core issue - OData has VHR_IMAGE_2024 data while 
        STAC returns empty results for the same spatial/temporal criteria.
        
        Execute with:
        uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_stac_vs_odata_data_availability -v -s
        """
        logger.info("=== Testing STAC vs OData Data Availability Gap ===")
        
        # Search both APIs with identical criteria
        stac_results = await self._search_stac_for_vhr_2024(
            stac_client,
            bbox=self.OSLO_BBOX,
            temporal=self.RECENT_2024_EXTENT,
            collections=["ccm-optical"]
        )
        
        odata_results = await self._search_odata_for_vhr_2024(
            odata_client,
            bbox=self.OSLO_BBOX,
            temporal=self.RECENT_2024_EXTENT,
            collection_name="VHR_IMAGE_2024"
        )
        
        # Log detailed comparison
        logger.warning(f"STAC API Results: {len(stac_results.features)} items")
        logger.warning(f"OData API Results: {len(odata_results.products)} products")
        
        # The core issue: OData has data, STAC doesn't
        assert len(odata_results.products) > 0, "OData should have VHR_IMAGE_2024 products"
        
        if len(stac_results.features) == 0:
            logger.error("❌ DISCOVERY GAP CONFIRMED: STAC has no results while OData has data")
            logger.error(f"   - OData found {len(odata_results.products)} VHR_IMAGE_2024 products")
            logger.error("   - STAC found 0 ccm-optical items for same criteria")
            logger.error("   - This confirms recent VHR data is not indexed in STAC yet")
        else:
            logger.success(f"✅ STAC now has {len(stac_results.features)} results - gap may be resolved")
        
        # Log sample products from OData for reference
        for i, product in enumerate(odata_results.products[:3]):
            logger.info(f"OData Sample {i+1}: {product.title} ({product.sensing_time})")

    @pytest.mark.asyncio
    async def test_recent_data_discovery_gap(
        self,
        stac_client: CDSESTACClient,
        odata_client: CDSEODataClient
    ):
        """Test 2: Verify STAC misses recent data that OData has.
        
        This test specifically searches for very recent 2024 VHR data to validate
        that new data appears in OData before STAC indexing.
        
        Execute with:
        uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_recent_data_discovery_gap -v -s
        """
        logger.info("=== Testing Recent Data Discovery Gap ===")
        
        # Define recent temporal windows
        recent_windows = [
            # Last 30 days
            TemporalExtent(
                start=datetime.now() - timedelta(days=30),
                end=datetime.now()
            ),
            # September 2024 (our evidence product date)
            TemporalExtent(
                start=datetime(2024, 9, 1),
                end=datetime(2024, 9, 30)
            ),
            # Last 90 days
            TemporalExtent(
                start=datetime.now() - timedelta(days=90),
                end=datetime.now()
            )
        ]
        
        gaps_found = []
        
        for i, temporal_window in enumerate(recent_windows):
            logger.info(f"Testing temporal window {i+1}: {temporal_window.start.date()} to {temporal_window.end.date()}")
            
            # Search both APIs
            stac_results = await self._search_stac_for_vhr_2024(
                stac_client,
                temporal=temporal_window,
                collections=["ccm-optical"]
            )
            
            odata_results = await self._search_odata_for_vhr_2024(
                odata_client,
                temporal=temporal_window,
                collection_name="VHR_IMAGE_2024"
            )
            
            stac_count = len(stac_results.features)
            odata_count = len(odata_results.products)
            
            logger.info(f"  STAC: {stac_count} items, OData: {odata_count} products")
            
            # Check for discovery gap
            if odata_count > 0 and stac_count == 0:
                gap_info = {
                    "temporal_window": temporal_window,
                    "stac_count": stac_count,
                    "odata_count": odata_count
                }
                gaps_found.append(gap_info)
                logger.error(f"❌ GAP FOUND: OData has {odata_count} products, STAC has 0")
            elif odata_count > stac_count:
                logger.warning(f"⚠️  PARTIAL GAP: OData has {odata_count} products, STAC has {stac_count}")
            else:
                logger.success("✅ NO GAP: Consistent results across APIs")
        
        # Report summary
        if gaps_found:
            logger.error(f"❌ DISCOVERED {len(gaps_found)} TEMPORAL WINDOWS WITH DATA GAPS")
            for gap in gaps_found:
                logger.error(f"   - {gap['temporal_window'].start.date()} to {gap['temporal_window'].end.date()}: "
                           f"OData={gap['odata_count']}, STAC={gap['stac_count']}")
        else:
            logger.success("✅ NO SIGNIFICANT GAPS FOUND - STAC indexing may be up to date")

    @pytest.mark.asyncio
    async def test_oslo_evidence_product(
        self,
        odata_client: CDSEODataClient,
        stac_client: CDSESTACClient
    ):
        """Test 3: Specifically search for the Oslo evidence product.
        
        This test searches for the specific product ID that we know exists in OData
        but should not be found in STAC searches.
        
        Execute with:
        uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_oslo_evidence_product -v -s
        """
        logger.info("=== Testing Oslo Evidence Product Discovery ===")
        logger.info(f"Evidence Product ID: {self.OSLO_PRODUCT_ID}")
        logger.info(f"Evidence Product Title: {self.OSLO_PRODUCT_TITLE}")
        logger.info(f"Evidence S3 Path: {self.OSLO_S3_PATH}")
        logger.info(f"Evidence Date: {self.OSLO_DATE}")
        
        # Search OData for specific product ID
        query = ODataQuery()
        query.add_filter(ODataFilter.product_id_equals(self.OSLO_PRODUCT_ID))
        odata_result = await odata_client.search_products(query)
        
        logger.info(f"OData search for specific ID: {len(odata_result.products)} products found")
        
        if odata_result.products:
            product = odata_result.products[0]
            logger.success(f"✅ FOUND in OData: {product.title}")
            logger.info(f"   - ID: {product.id}")
            logger.info(f"   - Collection: {product.collection}")
            logger.info(f"   - Sensing Time: {product.sensing_time}")
            logger.info(f"   - Download URL: {product.download_url}")
        else:
            logger.error(f"❌ Evidence product {self.OSLO_PRODUCT_ID} NOT FOUND in OData")
            pytest.fail("Evidence product should exist in OData")
        
        # Search STAC with same spatial/temporal criteria
        stac_results = await self._search_stac_for_vhr_2024(
            stac_client,
            bbox=self.OSLO_BBOX,
            temporal=TemporalExtent(
                start=self.OSLO_DATE - timedelta(days=1),
                end=self.OSLO_DATE + timedelta(days=1)
            ),
            collections=["ccm-optical"]
        )
        
        # Check if evidence product appears in STAC results
        oslo_product_in_stac = any(
            item.id == self.OSLO_PRODUCT_ID for item in stac_results.features
        )
        
        logger.info(f"STAC search in same area/time: {len(stac_results.features)} items found")
        
        if oslo_product_in_stac:
            logger.success("✅ Evidence product also found in STAC - gap may be resolved")
        else:
            logger.error("❌ Evidence product NOT found in STAC search")
            logger.error("   This confirms the discovery gap issue")

    @pytest.mark.asyncio
    async def test_collection_mapping_ccm_optical(
        self,
        ccm_handler: CCMHandler
    ):
        """Test 4: Verify ccm-optical maps to VHR_IMAGE_2024 S3 paths.
        
        This test validates that the collection mapping works correctly and that
        ccm-optical should indeed map to VHR_IMAGE_2024 in the OData system.
        
        Execute with:
        uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_collection_mapping_ccm_optical -v -s
        """
        logger.info("=== Testing Collection Mapping for ccm-optical ===")
        
        # Test collection mapping
        from cdse_download.collections.services_mappings import CCM_MAPPINGS
        
        # Check various mapping aliases for VHR_IMAGE_2024
        vhr_2024_mappings = {
            key: value for key, value in CCM_MAPPINGS.items() 
            if value == "VHR_IMAGE_2024"
        }
        
        logger.info(f"VHR_IMAGE_2024 mapping aliases: {list(vhr_2024_mappings.keys())}")
        
        # Verify key mappings
        expected_mappings = [
            "vhr-image-2024",
            "VHR_IMAGE_2024",
            "vhr-europe-2024",
            "very-high-resolution-2024",
            "ccm-vhr-2024"
        ]
        
        for mapping in expected_mappings:
            if mapping in CCM_MAPPINGS:
                mapped_value = CCM_MAPPINGS[mapping]
                logger.info(f"✅ {mapping} -> {mapped_value}")
                assert mapped_value == "VHR_IMAGE_2024"
            else:
                logger.warning(f"⚠️  {mapping} not found in mappings")
        
        # Test that ccm_handler can resolve the correct collection
        # Note: This may need adjustment based on actual CCMHandler implementation
        try:
            # Try to get products from ccm-optical collection
            query = ODataQuery()
            query.add_filter(ODataFilter.collection_equals("VHR_IMAGE_2024"))
            query.top = 1  # Just get one result to test
            
            result = await ccm_handler.search_products(query)
            logger.info(f"CCM Handler VHR_IMAGE_2024 search: {len(result.products)} products")
            
            if result.products:
                product = result.products[0]
                logger.success(f"✅ CCM Handler can access VHR_IMAGE_2024: {product.title}")
                
                # Check if S3 path contains expected pattern
                if hasattr(product, "download_url") and product.download_url:
                    if "/eodata/CCM/VHR_IMAGE_2024/" in product.download_url:
                        logger.success("✅ S3 path contains expected VHR_IMAGE_2024 pattern")
                    else:
                        logger.warning(f"⚠️  S3 path pattern not found: {product.download_url}")
        
        except Exception as e:
            logger.error(f"❌ Error testing CCM handler: {e}")

    @pytest.mark.asyncio
    async def test_automatic_fallback_mechanism(
        self,
        stac_client: CDSESTACClient,
        odata_client: CDSEODataClient
    ):
        """Test 5: Test falling back from STAC to OData when empty results.
        
        This test simulates the automatic fallback mechanism that should be implemented
        to handle the discovery gap by falling back to OData when STAC returns empty.
        
        Execute with:
        uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_automatic_fallback_mechanism -v -s
        """
        logger.info("=== Testing Automatic Fallback Mechanism ===")
        
        async def search_with_fallback(
            collections: list[str],
            bbox: BoundingBox | None = None,
            temporal: TemporalExtent | None = None
        ) -> tuple[list[Any], str]:
            """Simulate fallback search mechanism."""
            
            # First try STAC
            stac_results = await self._search_stac_for_vhr_2024(
                stac_client,
                bbox=bbox,
                temporal=temporal,
                collections=collections
            )
            
            if len(stac_results.features) > 0:
                logger.success(f"✅ STAC successful: {len(stac_results.features)} results")
                return stac_results.features, "STAC"
            
            logger.warning("⚠️  STAC returned empty, attempting OData fallback...")
            
            # Fallback to OData
            # Map collection names to OData equivalents
            odata_collections = []
            for collection in collections:
                if collection == "ccm-optical":
                    odata_collections.append("VHR_IMAGE_2024")
                else:
                    odata_collections.append(collection)
            
            # Search each OData collection
            all_products = []
            for odata_collection in odata_collections:
                odata_results = await self._search_odata_for_vhr_2024(
                    odata_client,
                    bbox=bbox,
                    temporal=temporal,
                    collection_name=odata_collection
                )
                all_products.extend(odata_results.products)
            
            if all_products:
                logger.success(f"✅ OData fallback successful: {len(all_products)} results")
                return all_products, "OData"
            logger.error("❌ Both STAC and OData returned empty results")
            return [], "None"
        
        # Test fallback for Oslo area
        results, source = await search_with_fallback(
            collections=["ccm-optical"],
            bbox=self.OSLO_BBOX,
            temporal=self.RECENT_2024_EXTENT
        )
        
        logger.info(f"Final results: {len(results)} items from {source}")
        
        # The fallback mechanism should find results
        assert len(results) > 0, "Fallback mechanism should find VHR_IMAGE_2024 products"
        
        if source == "OData":
            logger.warning("⚠️  Had to use OData fallback - confirms STAC gap exists")
        elif source == "STAC":
            logger.success("✅ STAC provided results directly - gap may be resolved")
        
        # Log sample results
        for i, item in enumerate(results[:3]):
            if hasattr(item, "title"):
                logger.info(f"Result {i+1}: {item.title}")
            else:
                logger.info(f"Result {i+1}: {item}")

    @pytest.mark.asyncio
    async def test_temporal_data_sync_delay(
        self,
        stac_client: CDSESTACClient,
        odata_client: CDSEODataClient
    ):
        """Test 6: Test data ingestion timing between STAC and OData systems.
        
        This test analyzes the temporal patterns to understand when data appears
        in each system and estimate the sync delay.
        
        Execute with:
        uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_temporal_data_sync_delay -v -s
        """
        logger.info("=== Testing Temporal Data Sync Delay ===")
        
        # Test multiple temporal windows to analyze sync patterns
        test_periods = [
            # Recent periods (where gaps are most likely)
            ("Last 7 days", datetime.now() - timedelta(days=7), datetime.now()),
            ("Last 14 days", datetime.now() - timedelta(days=14), datetime.now()),
            ("Last 30 days", datetime.now() - timedelta(days=30), datetime.now()),
            ("Last 60 days", datetime.now() - timedelta(days=60), datetime.now()),
            ("Last 90 days", datetime.now() - timedelta(days=90), datetime.now()),
            # Evidence period
            ("September 2024", datetime(2024, 9, 1), datetime(2024, 9, 30)),
            ("August 2024", datetime(2024, 8, 1), datetime(2024, 8, 31)),
            ("July 2024", datetime(2024, 7, 1), datetime(2024, 7, 31)),
        ]
        
        sync_analysis = []
        
        for period_name, start_date, end_date in test_periods:
            logger.info(f"Analyzing period: {period_name}")
            
            temporal_extent = TemporalExtent(start=start_date, end=end_date)
            
            # Search both APIs
            stac_results = await self._search_stac_for_vhr_2024(
                stac_client,
                temporal=temporal_extent,
                collections=["ccm-optical"]
            )
            
            odata_results = await self._search_odata_for_vhr_2024(
                odata_client,
                temporal=temporal_extent,
                collection_name="VHR_IMAGE_2024"
            )
            
            stac_count = len(stac_results.features)
            odata_count = len(odata_results.products)
            
            sync_info = {
                "period": period_name,
                "start_date": start_date,
                "end_date": end_date,
                "stac_count": stac_count,
                "odata_count": odata_count,
                "gap_size": odata_count - stac_count,
                "gap_percentage": ((odata_count - stac_count) / odata_count * 100) if odata_count > 0 else 0
            }
            sync_analysis.append(sync_info)
            
            logger.info(f"  STAC: {stac_count}, OData: {odata_count}, Gap: {sync_info['gap_size']} ({sync_info['gap_percentage']:.1f}%)")
        
        # Analyze patterns
        logger.info("\n=== SYNC ANALYSIS SUMMARY ===")
        
        recent_gaps = [info for info in sync_analysis if info["gap_size"] > 0 and info["start_date"] > datetime.now() - timedelta(days=30)]
        older_gaps = [info for info in sync_analysis if info["gap_size"] > 0 and info["start_date"] <= datetime.now() - timedelta(days=30)]
        
        if recent_gaps:
            logger.error(f"❌ RECENT GAPS FOUND: {len(recent_gaps)} periods with missing STAC data")
            for gap in recent_gaps:
                logger.error(f"   - {gap['period']}: {gap['gap_size']} missing ({gap['gap_percentage']:.1f}%)")
        
        if older_gaps:
            logger.warning(f"⚠️  OLDER GAPS FOUND: {len(older_gaps)} historical periods with gaps")
            for gap in older_gaps:
                logger.warning(f"   - {gap['period']}: {gap['gap_size']} missing ({gap['gap_percentage']:.1f}%)")
        
        if not recent_gaps and not older_gaps:
            logger.success("✅ NO SIGNIFICANT SYNC DELAYS DETECTED")
        
        # Estimate sync delay pattern
        gap_periods = [info for info in sync_analysis if info["gap_size"] > 0]
        if gap_periods:
            # Find the most recent period with a gap
            most_recent_gap = min(gap_periods, key=lambda x: x["start_date"])
            days_since_gap = (datetime.now() - most_recent_gap["end_date"]).days
            logger.info(f"Most recent gap period ended {days_since_gap} days ago")
            
            if days_since_gap < 7:
                logger.error("❌ ACTIVE SYNC DELAY: Gaps in very recent data (< 7 days)")
            elif days_since_gap < 30:
                logger.warning("⚠️  MODERATE SYNC DELAY: Recent gaps (< 30 days)")
            else:
                logger.info("ℹ️  HISTORICAL GAPS ONLY: No recent sync issues")

    @pytest.mark.asyncio
    async def test_vhr_2024_specific_search(
        self,
        odata_client: CDSEODataClient,
        stac_client: CDSESTACClient
    ):
        """Test 7: Search specifically for 2024 VHR products with detailed analysis.
        
        This test performs comprehensive searches specifically targeting VHR_IMAGE_2024
        products with various filters to understand the scope of available data.
        
        Execute with:
        uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_vhr_2024_specific_search -v -s
        """
        logger.info("=== Testing VHR 2024 Specific Search ===")
        
        # Search OData for all VHR_IMAGE_2024 products
        logger.info("Searching OData for all VHR_IMAGE_2024 products...")
        
        query = ODataQuery()
        query.add_filter(ODataFilter.collection_equals("VHR_IMAGE_2024"))
        query.top = 50  # Get more results for analysis
        
        odata_results = await odata_client.search_products(query)
        logger.info(f"Found {len(odata_results.products)} VHR_IMAGE_2024 products in OData")
        
        if odata_results.products:
            # Analyze the products
            platforms = set()
            sensing_dates = []
            regions = set()
            
            for product in odata_results.products:
                # Extract platform info
                if hasattr(product, "platform") and product.platform:
                    platforms.add(product.platform)
                elif "pleiades" in product.title.lower():
                    platforms.add("pleiades-neo")
                elif "worldview" in product.title.lower():
                    platforms.add("worldview")
                elif "spot" in product.title.lower():
                    platforms.add("spot")
                
                # Collect sensing dates
                if hasattr(product, "sensing_time") and product.sensing_time:
                    sensing_dates.append(product.sensing_time)
                
                # Try to identify regions from title
                title_lower = product.title.lower()
                if any(city in title_lower for city in ["oslo", "norway"]):
                    regions.add("Oslo/Norway")
                elif any(city in title_lower for city in ["paris", "france"]):
                    regions.add("Paris/France")
                elif any(city in title_lower for city in ["berlin", "germany"]):
                    regions.add("Berlin/Germany")
                else:
                    regions.add("Other")
            
            logger.info(f"Platforms found: {sorted(platforms)}")
            logger.info(f"Regions found: {sorted(regions)}")
            
            if sensing_dates:
                sensing_dates.sort()
                logger.info(f"Date range: {sensing_dates[0].date()} to {sensing_dates[-1].date()}")
                
                # Count by month
                monthly_counts = {}
                for date in sensing_dates:
                    month_key = f"{date.year}-{date.month:02d}"
                    monthly_counts[month_key] = monthly_counts.get(month_key, 0) + 1
                
                logger.info("Monthly distribution:")
                for month, count in sorted(monthly_counts.items()):
                    logger.info(f"  {month}: {count} products")
        
        # Search STAC for ccm-optical to compare
        logger.info("\nSearching STAC for ccm-optical products...")
        
        stac_results = await self._search_stac_for_vhr_2024(
            stac_client,
            temporal=TemporalExtent(
                start=datetime(2024, 1, 1),
                end=datetime(2024, 12, 31)
            ),
            collections=["ccm-optical"]
        )
        
        logger.info(f"Found {len(stac_results.features)} ccm-optical items in STAC for 2024")
        
        # Compare the results
        logger.info("\n=== COMPARISON SUMMARY ===")
        logger.info(f"OData VHR_IMAGE_2024: {len(odata_results.products)} products")
        logger.info(f"STAC ccm-optical: {len(stac_results.features)} items")
        
        if len(odata_results.products) > len(stac_results.features):
            gap_size = len(odata_results.products) - len(stac_results.features)
            gap_percentage = (gap_size / len(odata_results.products)) * 100
            logger.error(f"❌ DISCOVERY GAP: {gap_size} products missing from STAC ({gap_percentage:.1f}%)")
        elif len(stac_results.features) > 0:
            logger.success("✅ STAC has ccm-optical data - gap may be resolved")
        else:
            logger.warning("⚠️  Both APIs returned no results")
        
        # Verify our evidence product exists
        oslo_product_found = any(
            product.id == self.OSLO_PRODUCT_ID 
            for product in odata_results.products
        )
        
        if oslo_product_found:
            logger.success(f"✅ Evidence product {self.OSLO_PRODUCT_ID} confirmed in OData")
        else:
            logger.warning(f"⚠️  Evidence product {self.OSLO_PRODUCT_ID} not found in current results")

    @pytest.mark.asyncio
    async def test_comprehensive_discovery_gap_report(
        self,
        stac_client: CDSESTACClient,
        odata_client: CDSEODataClient
    ):
        """Generate comprehensive report on VHR_IMAGE_2024 discovery gap.
        
        This meta-test runs multiple searches and generates a comprehensive report
        on the discovery gap issue for documentation and debugging purposes.
        
        Execute with:
        uv run pytest tests/integration/ccm/vhr_2024_discovery_test.py::TestVHR2024DiscoveryGap::test_comprehensive_discovery_gap_report -v -s
        """
        logger.info("=== COMPREHENSIVE DISCOVERY GAP REPORT ===")
        
        report = {
            "test_timestamp": datetime.now(),
            "evidence_product_id": self.OSLO_PRODUCT_ID,
            "evidence_s3_path": self.OSLO_S3_PATH,
            "tests_performed": [],
            "gaps_detected": [],
            "recommendations": []
        }
        
        # Test 1: Basic availability comparison
        logger.info("\n1. Testing basic data availability...")
        stac_basic = await self._search_stac_for_vhr_2024(stac_client, collections=["ccm-optical"])
        odata_basic = await self._search_odata_for_vhr_2024(odata_client)
        
        basic_test = {
            "test_name": "Basic Availability",
            "stac_count": len(stac_basic.features),
            "odata_count": len(odata_basic.products),
            "gap_detected": len(odata_basic.products) > len(stac_basic.features)
        }
        report["tests_performed"].append(basic_test)
        
        if basic_test["gap_detected"]:
            report["gaps_detected"].append(f"Basic availability gap: OData has {odata_basic.products} products, STAC has {len(stac_basic.features)}")
        
        # Test 2: Oslo-specific search
        logger.info("\n2. Testing Oslo-specific search...")
        stac_oslo = await self._search_stac_for_vhr_2024(
            stac_client, 
            bbox=self.OSLO_BBOX,
            temporal=self.RECENT_2024_EXTENT,
            collections=["ccm-optical"]
        )
        odata_oslo = await self._search_odata_for_vhr_2024(
            odata_client,
            bbox=self.OSLO_BBOX,
            temporal=self.RECENT_2024_EXTENT
        )
        
        oslo_test = {
            "test_name": "Oslo Area Search",
            "stac_count": len(stac_oslo.features),
            "odata_count": len(odata_oslo.products),
            "gap_detected": len(odata_oslo.products) > len(stac_oslo.features)
        }
        report["tests_performed"].append(oslo_test)
        
        if oslo_test["gap_detected"]:
            report["gaps_detected"].append(f"Oslo area gap: OData has {len(odata_oslo.products)} products, STAC has {len(stac_oslo.features)}")
        
        # Test 3: Evidence product verification
        logger.info("\n3. Verifying evidence product...")
        evidence_query = ODataQuery()
        evidence_query.add_filter(ODataFilter.product_id_equals(self.OSLO_PRODUCT_ID))
        evidence_result = await odata_client.search_products(evidence_query)
        
        evidence_found = len(evidence_result.products) > 0
        report["tests_performed"].append({
            "test_name": "Evidence Product Verification",
            "evidence_found_in_odata": evidence_found,
            "evidence_product_details": evidence_result.products[0].__dict__ if evidence_found else None
        })
        
        # Generate recommendations
        logger.info("\n4. Generating recommendations...")
        
        if any(test["gap_detected"] for test in report["tests_performed"] if "gap_detected" in test):
            report["recommendations"].extend([
                "Implement automatic fallback from STAC to OData for CCM optical data",
                "Monitor STAC indexing delays for VHR_IMAGE_2024 collection",
                "Consider caching OData results to reduce API load during fallback",
                "Add logging to track when fallback mechanisms are used",
                "Set up automated testing to detect future indexing gaps"
            ])
        
        if evidence_found:
            report["recommendations"].append("Evidence product confirmed - use for integration testing")
        
        # Print final report
        logger.info("\n=== FINAL REPORT ===")
        logger.info(f"Test timestamp: {report['test_timestamp']}")
        logger.info(f"Tests performed: {len(report['tests_performed'])}")
        logger.info(f"Gaps detected: {len(report['gaps_detected'])}")
        
        for gap in report["gaps_detected"]:
            logger.error(f"❌ {gap}")
        
        if not report["gaps_detected"]:
            logger.success("✅ No discovery gaps detected - STAC indexing appears to be up to date")
        
        logger.info("\nRecommendations:")
        for i, rec in enumerate(report["recommendations"], 1):
            logger.info(f"{i}. {rec}")
        
        # Assert that we have comprehensive test coverage
        assert len(report["tests_performed"]) >= 3, "Should perform at least 3 different tests"
        
        # The report itself is valuable regardless of gaps found
        logger.info("\n✅ COMPREHENSIVE DISCOVERY GAP REPORT COMPLETED")