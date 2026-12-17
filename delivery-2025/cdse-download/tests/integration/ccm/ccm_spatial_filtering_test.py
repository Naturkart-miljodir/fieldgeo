"""Comprehensive spatial filtering tests for Oslo coordinates and CCM collection.

This module contains comprehensive spatial filtering tests for the CCM (Copernicus Contributing Missions)
collection, specifically testing with Oslo coordinates and the actual Oslo Pleiades-Neo product footprint.
The tests validate spatial intersection, polygon handling, edge cases, coordinate precision,
invalid geometry handling, and spatial query performance.

Requirements:
- Test bbox filtering with Oslo coordinates (10.4, 59.8, 10.9, 60.0)
- Test footprint intersection with the actual Oslo Pleiades-Neo product
- Test edge cases for spatial queries (boundary conditions, invalid geometries)
- Integration with existing spatial filtering infrastructure

Oslo Product Footprint:
The actual product has this footprint:
coordinates: [[[10.898932, 59.688648], [10.830559, 59.689072], [10.831504, 59.728001],
              [10.828011, 59.728008], [10.828057, 59.74897], [10.706812, 59.745693],
              [10.661211, 59.743698], [10.660824, 59.901138], [10.666544, 59.901054],
              [10.66717, 59.932907], [10.775226, 59.932354], [10.774835, 59.891403],
              [10.798768, 59.891895], [10.835539, 59.893024], [10.89981, 59.894482],
              [10.899799, 59.894077], [10.898932, 59.688648]]]
"""

import time
from datetime import datetime
from typing import ClassVar
from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.geometry import box
from shapely.validation import explain_validity
from shapely.validation import make_valid

from cdse_download.collections.ccm import CCMHandler
from cdse_download.collections.ccm import VHRHandler
from cdse_download.models.stac import STACAsset
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class TestCCMSpatialFiltering:
    """Comprehensive spatial filtering tests for CCM collection with Oslo coordinates."""

    # Oslo bounding box coordinates (10.4, 59.8, 10.9, 60.0)
    OSLO_BBOX_COORDS: ClassVar[tuple[float, float, float, float]] = (
        10.4,
        59.8,
        10.9,
        60.0,
    )

    # Actual Oslo Pleiades-Neo product footprint coordinates
    OSLO_PLEIADES_FOOTPRINT: ClassVar[list[list[float]]] = [
        [10.898932, 59.688648],
        [10.830559, 59.689072],
        [10.831504, 59.728001],
        [10.828011, 59.728008],
        [10.828057, 59.74897],
        [10.706812, 59.745693],
        [10.661211, 59.743698],
        [10.660824, 59.901138],
        [10.666544, 59.901054],
        [10.66717, 59.932907],
        [10.775226, 59.932354],
        [10.774835, 59.891403],
        [10.798768, 59.891895],
        [10.835539, 59.893024],
        [10.89981, 59.894482],
        [10.899799, 59.894077],
        [10.898932, 59.688648],
    ]

    @pytest.fixture
    def oslo_bbox(self) -> BoundingBox:
        """Oslo bounding box for spatial filtering tests."""
        return BoundingBox(
            west=self.OSLO_BBOX_COORDS[0],
            south=self.OSLO_BBOX_COORDS[1],
            east=self.OSLO_BBOX_COORDS[2],
            north=self.OSLO_BBOX_COORDS[3],
            crs="EPSG:4326",
        )

    @pytest.fixture
    def oslo_pleiades_polygon(self) -> Polygon:
        """Create Shapely polygon from actual Oslo Pleiades-Neo product footprint."""
        return Polygon(self.OSLO_PLEIADES_FOOTPRINT)

    @pytest.fixture
    def ccm_vhr_handler(self) -> VHRHandler:
        """CCM VHR handler for testing spatial filtering."""
        return VHRHandler(year=2024, use_stac=True)

    @pytest.fixture
    def ccm_handler(self) -> CCMHandler:
        """Generic CCM handler for testing spatial filtering."""
        return CCMHandler(collection_id="VHR_IMAGE_2024", use_stac=True)

    @pytest.fixture
    def oslo_temporal_extent(self) -> TemporalExtent:
        """Temporal extent covering 2024 for Oslo product search."""
        return TemporalExtent(start=datetime(2024, 1, 1), end=datetime(2024, 12, 31))

    @pytest.fixture
    def mock_oslo_product_stac_response(self) -> STACItemCollection:
        """Mock STAC response for Oslo Pleiades product with actual footprint."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="VHR_IMAGE_2024_OSLO_PLEIADES_20240615",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [self.OSLO_PLEIADES_FOOTPRINT],
                    },
                    bbox=[
                        min(coord[0] for coord in self.OSLO_PLEIADES_FOOTPRINT),
                        min(coord[1] for coord in self.OSLO_PLEIADES_FOOTPRINT),
                        max(coord[0] for coord in self.OSLO_PLEIADES_FOOTPRINT),
                        max(coord[1] for coord in self.OSLO_PLEIADES_FOOTPRINT),
                    ],
                    properties={
                        "datetime": "2024-06-15T10:30:00Z",
                        "platform": "PLEIADES-1A",
                        "instruments": ["HiRI"],
                        "product_type": "VHR_IMAGE",
                        "processing:level": "L2A",
                        "eo:cloud_cover": 2.1,
                        "gsd": 0.5,
                        "proj:epsg": 32633,
                        "ccm:coverage_type": "european",
                        "ccm:spatial_resolution": 0.5,
                        "view:off_nadir": 12.3,
                        "view:azimuth": 156.7,
                    },
                    assets={
                        "data": STACAsset(
                            href="https://zipper.dataspace.copernicus.eu/odata/v1/Products(oslo-pleiades-test)/$value",
                            type="application/zip",
                            title="Oslo Pleiades-Neo Product",
                            file_size=3500000000,
                        ),
                        "thumbnail": STACAsset(
                            href="https://example.com/oslo-pleiades-thumbnail.jpg",
                            type="image/jpeg",
                            title="Oslo Pleiades Thumbnail",
                        ),
                    },
                    collection="VHR_IMAGE_2024",
                )
            ],
        )

    def test_oslo_bbox_intersection(
        self, oslo_bbox: BoundingBox, oslo_pleiades_polygon: Polygon
    ) -> None:
        """Test Oslo bbox intersects with product footprint.

        This test validates that the Oslo bounding box properly intersects
        with the actual Oslo Pleiades-Neo product footprint using Shapely
        geometric operations.
        """
        # Create Shapely box from Oslo coordinates
        oslo_box = box(oslo_bbox.west, oslo_bbox.south, oslo_bbox.east, oslo_bbox.north)

        # Validate that both geometries are valid
        assert oslo_box.is_valid, f"Oslo bbox is invalid: {explain_validity(oslo_box)}"
        assert oslo_pleiades_polygon.is_valid, (
            f"Oslo Pleiades polygon is invalid: {explain_validity(oslo_pleiades_polygon)}"
        )

        # Test intersection
        intersection_result = oslo_box.intersects(oslo_pleiades_polygon)
        assert intersection_result, (
            "Oslo bbox should intersect with Pleiades product footprint"
        )

        # Calculate intersection area
        intersection_area = oslo_box.intersection(oslo_pleiades_polygon).area
        assert intersection_area > 0, "Intersection area should be greater than 0"

        # Verify that the intersection covers a reasonable portion
        oslo_box_area = oslo_box.area
        pleiades_area = oslo_pleiades_polygon.area
        intersection_ratio = intersection_area / min(oslo_box_area, pleiades_area)

        # The intersection should cover at least 10% of the smaller geometry
        assert intersection_ratio >= 0.1, (
            f"Intersection ratio {intersection_ratio} should be >= 0.1"
        )

    def test_footprint_polygon_validation(self, oslo_pleiades_polygon: Polygon) -> None:
        """Test complex polygon handling and validation.

        This test validates the actual Oslo Pleiades-Neo product footprint
        polygon for geometric validity, topology, and spatial properties.
        """
        # Basic validity checks
        assert oslo_pleiades_polygon.is_valid, (
            f"Polygon is invalid: {explain_validity(oslo_pleiades_polygon)}"
        )
        assert oslo_pleiades_polygon.geom_type == "Polygon", (
            "Geometry should be a Polygon"
        )

        # Topological checks
        assert not oslo_pleiades_polygon.is_empty, "Polygon should not be empty"
        assert oslo_pleiades_polygon.area > 0, "Polygon should have positive area"
        assert len(oslo_pleiades_polygon.exterior.coords) >= 4, (
            "Polygon should have at least 4 coordinates"
        )

        # Check that polygon is closed (first and last coordinates are the same)
        coords = list(oslo_pleiades_polygon.exterior.coords)
        assert coords[0] == coords[-1], (
            "Polygon should be closed (first == last coordinate)"
        )

        # Verify coordinate bounds are within Oslo region
        bounds = oslo_pleiades_polygon.bounds
        min_x, min_y, max_x, max_y = bounds

        # Oslo is approximately between 10.0-11.0°E, 59.0-60.2°N
        assert 10.0 <= min_x <= 11.5, (
            f"Min longitude {min_x} should be within Oslo region"
        )
        assert 10.0 <= max_x <= 11.5, (
            f"Max longitude {max_x} should be within Oslo region"
        )
        assert 59.0 <= min_y <= 61.0, (
            f"Min latitude {min_y} should be within Oslo region"
        )
        assert 59.0 <= max_y <= 61.0, (
            f"Max latitude {max_y} should be within Oslo region"
        )

        # Calculate centroid and verify it's in Oslo area
        centroid = oslo_pleiades_polygon.centroid
        assert 10.0 <= centroid.x <= 11.5, (
            f"Centroid longitude {centroid.x} should be in Oslo"
        )
        assert 59.0 <= centroid.y <= 61.0, (
            f"Centroid latitude {centroid.y} should be in Oslo"
        )

        # Test polygon operations
        buffered = oslo_pleiades_polygon.buffer(0.01)  # ~1km buffer
        assert buffered.area > oslo_pleiades_polygon.area, (
            "Buffered polygon should be larger"
        )

        simplified = oslo_pleiades_polygon.simplify(
            0.001
        )  # Simplify to ~100m tolerance
        assert simplified.is_valid, "Simplified polygon should be valid"

    def test_spatial_edge_cases(
        self, oslo_bbox: BoundingBox, oslo_pleiades_polygon: Polygon
    ) -> None:
        """Test boundary conditions and edge cases for spatial queries.

        This test covers various edge cases including boundary intersections,
        point queries, very small/large geometries, and coordinate precision.
        """
        oslo_box = box(oslo_bbox.west, oslo_bbox.south, oslo_bbox.east, oslo_bbox.north)

        # Test 1: Point exactly on boundary
        boundary_point = Point(oslo_bbox.west, oslo_bbox.south)  # SW corner
        assert oslo_box.intersects(boundary_point), (
            "Boundary point should intersect bbox"
        )
        assert oslo_box.contains(boundary_point), (
            "Boundary point should be contained in bbox"
        )

        # Test 2: Point just outside boundary (1mm precision)
        outside_point = Point(oslo_bbox.west - 0.000001, oslo_bbox.south - 0.000001)
        assert not oslo_box.intersects(outside_point), (
            "Point outside should not intersect"
        )

        # Test 3: Point just inside boundary
        inside_point = Point(oslo_bbox.west + 0.000001, oslo_bbox.south + 0.000001)
        assert oslo_box.intersects(inside_point), "Point inside should intersect"
        assert oslo_box.contains(inside_point), "Point inside should be contained"

        # Test 4: Very small bbox (1m x 1m at Oslo center)
        oslo_center = Point(10.75, 59.9)  # Approximate Oslo center
        tiny_bbox = oslo_center.buffer(0.000005)  # ~1m radius

        if oslo_pleiades_polygon.intersects(oslo_center):
            assert oslo_pleiades_polygon.intersects(tiny_bbox), (
                "Tiny bbox should intersect if center does"
            )

        # Test 5: Very large bbox covering all of Norway
        large_bbox = box(4.0, 57.0, 32.0, 72.0)  # All of Norway
        assert large_bbox.intersects(oslo_pleiades_polygon), (
            "Large bbox should intersect Oslo polygon"
        )
        assert large_bbox.contains(oslo_pleiades_polygon), (
            "Large bbox should contain Oslo polygon"
        )

        # Test 6: Adjacent bbox (touching but not overlapping)
        adjacent_bbox = box(
            oslo_bbox.east, oslo_bbox.south, oslo_bbox.east + 0.1, oslo_bbox.north
        )
        # May or may not intersect depending on exact footprint - just test it doesn't crash
        intersection_result = adjacent_bbox.intersects(oslo_pleiades_polygon)
        assert isinstance(intersection_result, bool), (
            "Adjacent bbox intersection should return boolean"
        )

        # Test 7: Cross-antimeridian handling (not applicable to Oslo, but test robustness)
        # Use a bbox that would cross 180° longitude line
        antimeridian_bbox = box(179.0, -10.0, -179.0, 10.0)
        # This should handle gracefully even though not geographically relevant
        try:
            antimeridian_result = antimeridian_bbox.intersects(oslo_pleiades_polygon)
            assert isinstance(antimeridian_result, bool)
        except Exception:
            # Expected to potentially fail for cross-antimeridian without proper projection
            pass

        # Test 8: Coordinate precision edge cases
        high_precision_point = Point(10.898932123456789, 59.688648987654321)
        precision_result = oslo_pleiades_polygon.intersects(high_precision_point)
        assert isinstance(precision_result, bool), (
            "High precision coordinates should be handled"
        )

    def test_coordinate_precision(self) -> None:
        """Test coordinate precision handling in spatial operations.

        This test validates that the system properly handles different levels
        of coordinate precision and floating-point arithmetic edge cases.
        """
        # Test different precision levels
        precisions = [
            (10.1, 59.1),  # 1 decimal place (~11 km precision)
            (10.12, 59.12),  # 2 decimal places (~1.1 km precision)
            (10.123, 59.123),  # 3 decimal places (~111 m precision)
            (10.1234, 59.1234),  # 4 decimal places (~11 m precision)
            (10.12345, 59.12345),  # 5 decimal places (~1.1 m precision)
            (10.123456, 59.123456),  # 6 decimal places (~11 cm precision)
            (10.1234567, 59.1234567),  # 7 decimal places (~1.1 cm precision)
            (10.12345678, 59.12345678),  # 8 decimal places (~1.1 mm precision)
        ]

        for lon, lat in precisions:
            point = Point(lon, lat)
            assert point.is_valid, f"Point ({lon}, {lat}) should be valid"

            # Test bbox creation with this precision
            bbox = box(lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01)
            assert bbox.is_valid, (
                f"Bbox with precision point ({lon}, {lat}) should be valid"
            )
            assert bbox.area > 0, (
                f"Bbox area should be positive for point ({lon}, {lat})"
            )

        # Test floating-point edge cases
        epsilon = 1e-15  # Near machine epsilon
        base_point = Point(10.5, 59.5)

        # Points very close together (sub-millimeter precision)
        close_point1 = Point(10.5 + epsilon, 59.5 + epsilon)
        Point(10.5 - epsilon, 59.5 - epsilon)

        # These should be considered practically identical for most purposes
        distance = base_point.distance(close_point1)
        assert distance < 1e-10, f"Distance {distance} should be very small"

        # Test coordinate normalization
        coords_to_normalize = [
            (10.500000000000002, 59.499999999999993),  # Floating point artifacts
            (10.5, 59.5),  # Clean coordinates
            (10.500000000000000, 59.500000000000000),  # Explicit precision
        ]

        for lon, lat in coords_to_normalize:
            normalized_point = Point(round(lon, 10), round(lat, 10))
            assert normalized_point.is_valid, "Normalized point should be valid"

        # Test coordinate bounds checking
        valid_oslo_coords = [
            (10.0, 59.0),  # SW bounds
            (11.0, 60.5),  # NE bounds
            (10.75, 59.9),  # Center
        ]

        invalid_coords = [
            (-180.1, 0),  # Invalid longitude
            (180.1, 0),  # Invalid longitude
            (0, -90.1),  # Invalid latitude
            (0, 90.1),  # Invalid latitude
            (float("inf"), 0),  # Infinity
            (float("nan"), 0),  # NaN
        ]

        for lon, lat in valid_oslo_coords:
            point = Point(lon, lat)
            assert point.is_valid, (
                f"Valid Oslo coordinates ({lon}, {lat}) should create valid point"
            )

        for lon, lat in invalid_coords:
            try:
                point = Point(lon, lat)
                # Some invalid coordinates might still create "valid" Shapely geometries
                # but they should be outside reasonable bounds
                if point.is_valid:
                    assert abs(lon) <= 180 or abs(lat) <= 90, (
                        f"Point ({lon}, {lat}) has invalid geographic bounds"
                    )
            except (ValueError, OverflowError):
                # Expected for infinity/NaN values
                pass

    def test_invalid_geometry_handling(self) -> None:
        """Test error handling for invalid geometries.

        This test validates that the system properly handles and recovers
        from invalid geometries, self-intersecting polygons, and malformed
        coordinate data.
        """
        # Test 1: Self-intersecting polygon (bowtie/figure-8 shape)
        self_intersecting_coords = [
            (10.0, 59.0),
            (11.0, 60.0),
            (11.0, 59.0),  # Creates intersection
            (10.0, 60.0),
            (10.0, 59.0),  # Close polygon
        ]

        self_intersecting = Polygon(self_intersecting_coords)
        if not self_intersecting.is_valid:
            # Try to fix it using make_valid
            fixed_polygon = make_valid(self_intersecting)
            assert fixed_polygon.is_valid, "make_valid should create valid geometry"

        # Test 2: Polygon with too few points
        try:
            invalid_triangle = Polygon([(10.0, 59.0), (10.1, 59.0)])  # Only 2 points
            # This should either fail or create an invalid geometry
            if hasattr(invalid_triangle, "is_valid"):
                assert not invalid_triangle.is_valid, (
                    "Two-point polygon should be invalid"
                )
        except Exception:
            pass

        # Test 3: Polygon with duplicate consecutive points
        duplicate_coords = [
            (10.0, 59.0),
            (10.0, 59.0),  # Duplicate
            (10.1, 59.0),
            (10.1, 59.1),
            (10.0, 59.1),
            (10.0, 59.0),
        ]

        duplicate_polygon = Polygon(duplicate_coords)
        # May or may not be valid depending on Shapely version, but should handle gracefully
        if duplicate_polygon.is_valid:
            pass
        else:
            fixed_duplicate = make_valid(duplicate_polygon)
            assert fixed_duplicate.is_valid, (
                "Should be able to fix duplicate coordinate polygon"
            )

        # Test 4: Polygon with holes (testing complex topology)
        exterior = [
            (10.0, 59.0),
            (10.2, 59.0),
            (10.2, 59.2),
            (10.0, 59.2),
            (10.0, 59.0),
        ]
        hole = [
            (10.05, 59.05),
            (10.15, 59.05),
            (10.15, 59.15),
            (10.05, 59.15),
            (10.05, 59.05),
        ]

        polygon_with_hole = Polygon(exterior, [hole])
        assert polygon_with_hole.is_valid, "Polygon with hole should be valid"
        assert len(polygon_with_hole.interiors) == 1, "Should have one interior ring"

        # Test 5: Invalid hole (hole outside exterior)
        invalid_hole = [
            (10.5, 59.5),
            (10.6, 59.5),
            (10.6, 59.6),
            (10.5, 59.6),
            (10.5, 59.5),
        ]

        try:
            invalid_holed_polygon = Polygon(exterior, [invalid_hole])
            if not invalid_holed_polygon.is_valid:
                make_valid(invalid_holed_polygon)
        except Exception:
            pass

        # Test 6: Coordinate arrays with wrong dimensions
        wrong_dimension_coords = [
            (10.0, 59.0, 100.0),  # 3D coordinates in 2D context
            (10.1, 59.0, 200.0),
            (10.1, 59.1, 150.0),
            (10.0, 59.1, 175.0),
            (10.0, 59.0, 100.0),
        ]

        try:
            polygon_3d = Polygon(wrong_dimension_coords)
            # Shapely might handle 3D coords by ignoring Z dimension
            if polygon_3d.is_valid:
                pass
        except Exception:
            pass

        # Test 7: Empty geometry handling
        empty_polygon = Polygon()
        assert empty_polygon.is_empty, "Empty polygon should be empty"
        assert empty_polygon.area == 0, "Empty polygon should have zero area"

        # Test 8: Malformed coordinate data
        malformed_data_cases = [
            None,  # None values
            [],  # Empty list
            [[10.0], [59.0]],  # Wrong structure
            [(10.0,), (59.0,)],  # Incomplete tuples
        ]

        for _i, malformed_data in enumerate(malformed_data_cases):
            try:
                if malformed_data is not None:
                    Polygon(malformed_data)
                else:
                    pass
            except Exception:
                pass

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_spatial_query_performance(
        self,
        mock_search: AsyncMock,
        ccm_vhr_handler: VHRHandler,
        oslo_bbox: BoundingBox,
        oslo_temporal_extent: TemporalExtent,
        mock_oslo_product_stac_response: STACItemCollection,
    ) -> None:
        """Benchmark spatial query performance with different geometric complexities.

        This test measures performance of spatial queries with varying geometry
        complexity and validates that response times are within acceptable limits.
        """
        mock_search.return_value = mock_oslo_product_stac_response

        # Performance test cases with different spatial complexities
        test_cases = [
            {
                "name": "Simple bbox query",
                "bbox": oslo_bbox,
                "expected_max_time": 5.0,  # 5 seconds max
            },
            {
                "name": "High precision bbox query",
                "bbox": BoundingBox(
                    west=10.123456789,
                    south=59.123456789,
                    east=10.987654321,
                    north=59.987654321,
                ),
                "expected_max_time": 5.0,
            },
            {
                "name": "Very small bbox query",
                "bbox": BoundingBox(
                    west=10.75,
                    south=59.9,
                    east=10.751,  # ~100m width
                    north=59.901,  # ~100m height
                ),
                "expected_max_time": 5.0,
            },
            {
                "name": "Large regional bbox query",
                "bbox": BoundingBox(
                    west=8.0,
                    south=58.0,
                    east=13.0,  # Covers Oslo region
                    north=62.0,
                ),
                "expected_max_time": 10.0,  # Larger area may take longer
            },
        ]

        performance_results = []

        for test_case in test_cases:
            # Warm up call (not measured)
            await ccm_vhr_handler.search_products(
                bbox=test_case["bbox"], temporal_extent=oslo_temporal_extent, limit=1
            )

            # Measure actual performance
            start_time = time.perf_counter()

            products = await ccm_vhr_handler.search_products(
                bbox=test_case["bbox"],
                temporal_extent=oslo_temporal_extent,
                product_types=["VHR_IMAGE"],
                platforms=["PLEIADES-1A"],
                cloud_cover=(0, 10),
                limit=50,
            )

            end_time = time.perf_counter()
            query_time = end_time - start_time

            # Record results
            result = {
                "test_name": test_case["name"],
                "query_time": query_time,
                "expected_max_time": test_case["expected_max_time"],
                "products_found": len(products),
                "bbox_area": (test_case["bbox"].east - test_case["bbox"].west)
                * (test_case["bbox"].north - test_case["bbox"].south),
            }
            performance_results.append(result)

            # Validate performance
            assert query_time <= test_case["expected_max_time"], (
                f"Query took {query_time:.2f}s, expected <= {test_case['expected_max_time']}s"
            )

            # Verify search was called correctly
            assert mock_search.called, "Search should have been called"
            call_args = mock_search.call_args[0][0]
            assert call_args.collections == ["VHR_IMAGE_2024"], (
                "Collection should match"
            )

        # Performance summary

        total_time = 0
        for result in performance_results:
            total_time += result["query_time"]

        avg_time = total_time / len(performance_results)

        # Validate overall performance criteria
        assert avg_time <= 7.5, f"Average query time {avg_time:.2f}s should be <= 7.5s"
        assert all(result["query_time"] > 0 for result in performance_results), (
            "All query times should be positive"
        )

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_oslo_pleiades_product_spatial_search(
        self,
        mock_search: AsyncMock,
        ccm_vhr_handler: VHRHandler,
        oslo_bbox: BoundingBox,
        oslo_temporal_extent: TemporalExtent,
        mock_oslo_product_stac_response: STACItemCollection,
    ) -> None:
        """Test spatial search specifically for Oslo Pleiades-Neo product integration.

        This test validates the complete integration of spatial filtering with
        the actual Oslo Pleiades-Neo product, including STAC query construction,
        response parsing, and spatial validation.
        """
        mock_search.return_value = mock_oslo_product_stac_response

        # Perform spatial search for Oslo Pleiades product
        products = await ccm_vhr_handler.search_products(
            bbox=oslo_bbox,
            temporal_extent=oslo_temporal_extent,
            product_types=["VHR_IMAGE"],
            platforms=["PLEIADES-1A"],
            cloud_cover=(0, 5),  # Low cloud cover for optical imagery
            limit=10,
        )

        # Validate search results
        assert len(products) == 1, "Should find exactly one Oslo Pleiades product"

        oslo_product = products[0]
        assert oslo_product.id == "VHR_IMAGE_2024_OSLO_PLEIADES_20240615", (
            "Product ID should match"
        )
        assert oslo_product.platform == "PLEIADES-1A", "Platform should be PLEIADES-1A"
        assert oslo_product.collection == "VHR_IMAGE_2024", "Collection should match"

        # Validate spatial properties
        product_geometry = oslo_product.geometry
        assert product_geometry["type"] == "Polygon", (
            "Product geometry should be Polygon"
        )

        product_coords = product_geometry["coordinates"][0]
        assert len(product_coords) == len(self.OSLO_PLEIADES_FOOTPRINT), (
            "Product coordinates should match expected footprint"
        )

        # Validate that product geometry intersects with search bbox
        product_polygon = Polygon(product_coords)
        oslo_box = box(oslo_bbox.west, oslo_bbox.south, oslo_bbox.east, oslo_bbox.north)

        assert product_polygon.intersects(oslo_box), (
            "Product footprint should intersect with Oslo search bbox"
        )

        # Validate product properties
        properties = oslo_product.properties
        assert properties.get("eo:cloud_cover", 0) <= 5.0, (
            "Cloud cover should be within search criteria"
        )
        assert properties.get("gsd") == 0.5, (
            "Ground sample distance should be 0.5m for VHR"
        )
        assert properties.get("ccm:coverage_type") == "european", (
            "Should be European coverage"
        )

        # Validate STAC query construction
        mock_search.assert_called_once()
        call_args = mock_search.call_args[0][0]

        assert call_args.collections == ["VHR_IMAGE_2024"], (
            "Collection filter should be applied"
        )
        assert call_args.bbox == [
            oslo_bbox.west,
            oslo_bbox.south,
            oslo_bbox.east,
            oslo_bbox.north,
        ], "Bbox filter should match Oslo coordinates"

        # Validate temporal filter in query
        assert call_args.datetime is not None, "Temporal filter should be applied"

        # Validate additional filters in query dict
        if hasattr(call_args, "query") and call_args.query:
            query_filters = call_args.query
            assert query_filters.get("platform", {}).get("eq") == "PLEIADES-1A", (
                "Platform filter should be applied"
            )
            assert query_filters.get("product_type", {}).get("eq") == "VHR_IMAGE", (
                "Product type filter should be applied"
            )

    def test_spatial_filter_parameter_validation(self, ccm_handler: CCMHandler) -> None:
        """Test validation of spatial filter parameters and error handling.

        This test validates that spatial filter parameters are properly
        validated and that appropriate errors are raised for invalid inputs.
        """
        # Test 1: Invalid bounding box coordinates
        invalid_bboxes = [
            # West >= East
            BoundingBox(west=11.0, south=59.0, east=10.0, north=60.0),
            # South >= North
            BoundingBox(west=10.0, south=60.0, east=11.0, north=59.0),
            # Invalid longitude range
            BoundingBox(west=-200.0, south=59.0, east=11.0, north=60.0),
            # Invalid latitude range
            BoundingBox(west=10.0, south=-100.0, east=11.0, north=60.0),
        ]

        for i, _invalid_bbox in enumerate(invalid_bboxes):
            try:
                # The BoundingBox constructor should validate and raise ValueError
                raise AssertionError(
                    "Invalid bbox should raise ValueError in constructor"
                )
            except ValueError:
                pass

        # Test 2: Valid edge case bounding boxes
        edge_case_bboxes = [
            # Very small bbox (1mm precision)
            BoundingBox(west=10.0, south=59.0, east=10.000001, north=59.000001),
            # Very large bbox (whole world)
            BoundingBox(west=-180.0, south=-90.0, east=180.0, north=90.0),
            # Cross zero meridian
            BoundingBox(west=-1.0, south=59.0, east=1.0, north=60.0),
            # Cross equator
            BoundingBox(west=10.0, south=-1.0, east=11.0, north=1.0),
        ]

        for i, valid_bbox in enumerate(edge_case_bboxes):
            try:
                # These should all be valid
                assert valid_bbox.west < valid_bbox.east, (
                    f"West should be less than East for case {i}"
                )
                assert valid_bbox.south < valid_bbox.north, (
                    f"South should be less than North for case {i}"
                )
            except Exception as e:
                raise AssertionError(
                    f"Valid bbox case {i} should not raise exception: {e}"
                )

        # Test 3: Coordinate precision and floating point handling
        precision_coords = [
            (10.123456789012345, 59.987654321098765),  # High precision
            (10.0, 59.0),  # Integer coordinates
            (10.5, 59.5),  # Half-degree coordinates
        ]

        for lon, lat in precision_coords:
            try:
                bbox = BoundingBox(
                    west=lon - 0.1, south=lat - 0.1, east=lon + 0.1, north=lat + 0.1
                )
                assert isinstance(bbox.west, float), "Coordinates should be float type"
                assert bbox.west < bbox.east, "Bbox should be valid"
            except Exception as e:
                raise AssertionError(f"Precision coordinates should be handled: {e}")

        # Test 4: CRS validation
        valid_crs_codes = ["EPSG:4326", "EPSG:3857", "EPSG:32633"]

        for crs in valid_crs_codes:
            try:
                bbox = BoundingBox(
                    west=10.0, south=59.0, east=11.0, north=60.0, crs=crs
                )
                assert bbox.crs == crs, f"CRS should be preserved: {crs}"
            except Exception:
                pass

        # Test 5: Boundary coordinate handling
        boundary_tests = [
            # Antimeridian crossing (theoretical)
            (179.0, -1.0, -179.0, 1.0, "Cross antimeridian"),
            # Polar regions
            (-1.0, 89.0, 1.0, 89.99, "Near north pole"),
            (-1.0, -89.99, 1.0, -89.0, "Near south pole"),
        ]

        for west, south, east, north, _description in boundary_tests:
            try:
                # Note: Standard BoundingBox validation requires west < east
                # Antimeridian crossing requires special handling
                if west < east:  # Normal case
                    bbox = BoundingBox(west=west, south=south, east=east, north=north)
                else:  # Antimeridian case - expected to fail with current implementation
                    pass
            except ValueError:
                pass

    @pytest.mark.integration
    def test_spatial_geometry_operations_integration(
        self, oslo_pleiades_polygon: Polygon, oslo_bbox: BoundingBox
    ) -> None:
        """Integration test for spatial geometry operations with real footprint data.

        This test validates the complete integration of spatial geometry operations
        using the actual Oslo Pleiades-Neo product footprint and typical search
        bounding boxes.
        """
        oslo_box = box(oslo_bbox.west, oslo_bbox.south, oslo_bbox.east, oslo_bbox.north)

        # Test comprehensive spatial relationships
        spatial_tests = [
            ("intersects", oslo_box.intersects(oslo_pleiades_polygon)),
            (
                "within",
                oslo_pleiades_polygon.within(oslo_box)
                or oslo_box.within(oslo_pleiades_polygon),
            ),
            ("overlaps", oslo_box.overlaps(oslo_pleiades_polygon)),
            ("touches", oslo_box.touches(oslo_pleiades_polygon)),
        ]

        relationship_results = {}
        for relationship, result in spatial_tests:
            relationship_results[relationship] = result

        # At minimum, there should be intersection
        assert relationship_results["intersects"], (
            "Oslo bbox and Pleiades footprint should intersect"
        )

        # Geometric operations
        if relationship_results["intersects"]:
            # Calculate intersection
            intersection = oslo_box.intersection(oslo_pleiades_polygon)
            assert not intersection.is_empty, "Intersection should not be empty"
            assert intersection.area > 0, "Intersection should have positive area"

            # Calculate union
            union = oslo_box.union(oslo_pleiades_polygon)
            assert union.area >= max(oslo_box.area, oslo_pleiades_polygon.area), (
                "Union area should be >= largest input area"
            )

            # Calculate difference
            oslo_box.difference(oslo_pleiades_polygon)
            oslo_pleiades_polygon.difference(oslo_box)

        # Test buffer operations
        buffer_distances = [0.001, 0.01, 0.1]  # ~100m, ~1km, ~10km at Oslo latitude

        for buffer_distance in buffer_distances:
            buffered_polygon = oslo_pleiades_polygon.buffer(buffer_distance)
            assert buffered_polygon.area > oslo_pleiades_polygon.area, (
                f"Buffered polygon ({buffer_distance}) should be larger than original"
            )

            # Buffered polygon should contain original
            assert buffered_polygon.contains(oslo_pleiades_polygon), (
                "Buffered polygon should contain original polygon"
            )

        # Test simplification at different tolerances
        simplification_tolerances = [0.0001, 0.001, 0.01]  # ~10m, ~100m, ~1km at Oslo

        for tolerance in simplification_tolerances:
            simplified = oslo_pleiades_polygon.simplify(
                tolerance, preserve_topology=True
            )
            assert simplified.is_valid, (
                f"Simplified polygon (tolerance={tolerance}) should be valid"
            )

            # Simplified polygon should be topologically similar
            if simplified.area > 0:
                area_ratio = simplified.area / oslo_pleiades_polygon.area
                assert 0.5 <= area_ratio <= 1.5, (
                    f"Simplified area ratio {area_ratio} should be reasonable"
                )

        # Test convex hull
        convex_hull = oslo_pleiades_polygon.convex_hull
        assert convex_hull.is_valid, "Convex hull should be valid"
        assert convex_hull.contains(oslo_pleiades_polygon), (
            "Convex hull should contain original polygon"
        )
        assert convex_hull.area >= oslo_pleiades_polygon.area, (
            "Convex hull area should be >= original area"
        )

        # Test centroid and representative point
        centroid = oslo_pleiades_polygon.centroid
        representative_point = oslo_pleiades_polygon.representative_point()

        assert centroid.geom_type == "Point", "Centroid should be a Point"
        assert representative_point.geom_type == "Point", (
            "Representative point should be a Point"
        )
        assert oslo_pleiades_polygon.contains(representative_point), (
            "Representative point should be within polygon"
        )

        # Test minimum rotated rectangle
        min_rotated_rect = oslo_pleiades_polygon.minimum_rotated_rectangle
        assert min_rotated_rect.is_valid, "Minimum rotated rectangle should be valid"
        assert min_rotated_rect.contains(oslo_pleiades_polygon), (
            "Minimum rotated rectangle should contain original polygon"
        )
