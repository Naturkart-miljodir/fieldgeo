"""OData filter expression builder.

This module contains the ODataFilter class for building complex OData filter
expressions with proper escaping and validation.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


@dataclass
class ODataFilter:
    """OData filter expression builder.

    Provides a fluent interface for building complex OData filter expressions
    with proper escaping and validation.
    """

    expression: str = ""

    def __str__(self) -> str:
        """Return the filter expression string."""
        return self.expression

    def __bool__(self) -> bool:
        """Return True if filter has content."""
        return bool(self.expression)

    def eq(self, field: str, value: Any) -> "ODataFilter":
        """Add equality filter.

        Args:
            field: Field name
            value: Value to match

        Returns:
            Self for method chaining
        """
        return self._add_condition(field, "eq", value)

    def ne(self, field: str, value: Any) -> "ODataFilter":
        """Add not equal filter.

        Args:
            field: Field name
            value: Value to not match

        Returns:
            Self for method chaining
        """
        return self._add_condition(field, "ne", value)

    def gt(self, field: str, value: Any) -> "ODataFilter":
        """Add greater than filter.

        Args:
            field: Field name
            value: Value to compare against

        Returns:
            Self for method chaining
        """
        return self._add_condition(field, "gt", value)

    def ge(self, field: str, value: Any) -> "ODataFilter":
        """Add greater than or equal filter.

        Args:
            field: Field name
            value: Value to compare against

        Returns:
            Self for method chaining
        """
        return self._add_condition(field, "ge", value)

    def lt(self, field: str, value: Any) -> "ODataFilter":
        """Add less than filter.

        Args:
            field: Field name
            value: Value to compare against

        Returns:
            Self for method chaining
        """
        return self._add_condition(field, "lt", value)

    def le(self, field: str, value: Any) -> "ODataFilter":
        """Add less than or equal filter.

        Args:
            field: Field name
            value: Value to compare against

        Returns:
            Self for method chaining
        """
        return self._add_condition(field, "le", value)

    def contains(self, field: str, value: str) -> "ODataFilter":
        """Add contains filter for string fields.

        Args:
            field: Field name
            value: String value to search for

        Returns:
            Self for method chaining
        """
        escaped_value = self._escape_string(value)
        condition = f"contains({field}, '{escaped_value}')"
        return self._add_expression(condition)

    def startswith(self, field: str, value: str) -> "ODataFilter":
        """Add starts with filter for string fields.

        Args:
            field: Field name
            value: String value to match at start

        Returns:
            Self for method chaining
        """
        escaped_value = self._escape_string(value)
        condition = f"startswith({field}, '{escaped_value}')"
        return self._add_expression(condition)

    def endswith(self, field: str, value: str) -> "ODataFilter":
        """Add ends with filter for string fields.

        Args:
            field: Field name
            value: String value to match at end

        Returns:
            Self for method chaining
        """
        escaped_value = self._escape_string(value)
        condition = f"endswith({field}, '{escaped_value}')"
        return self._add_expression(condition)

    def intersects(self, field: str, geometry: str) -> "ODataFilter":
        """Add spatial intersects filter.

        Args:
            field: Geometry field name
            geometry: WKT geometry string

        Returns:
            Self for method chaining
        """
        condition = f"geo.intersects({field}, geography'{geometry}')"
        return self._add_expression(condition)

    def date_range(self, field: str, start: datetime, end: datetime) -> "ODataFilter":
        """Add date range filter with proper field handling.

        Args:
            field: Date field name
            start: Start datetime
            end: End datetime

        Returns:
            Self for method chaining
        """
        start_str = start.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        end_str = end.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        
        if "ContentDate" in field:
            # Use ContentDate/Start for content date queries
            condition = f"(ContentDate/Start ge {start_str} and ContentDate/Start lt {end_str})"
        else:
            # Use direct field comparison for other date fields
            condition = f"({field} ge {start_str} and {field} le {end_str})"
        
        return self._add_expression(condition)

    def collection(self, collection_name: str) -> "ODataFilter":
        """Add collection filter.

        Args:
            collection_name: Collection name to filter by

        Returns:
            Self for method chaining
        """
        return self.eq("Collection", collection_name)

    def platform(self, platform_name: str) -> "ODataFilter":
        """Add platform filter.

        Args:
            platform_name: Platform name to filter by

        Returns:
            Self for method chaining
        """
        return self.eq("Platform", platform_name)

    def instrument(self, instrument_name: str) -> "ODataFilter":
        """Add instrument filter.

        Args:
            instrument_name: Instrument name to filter by

        Returns:
            Self for method chaining
        """
        return self.eq("Instrument", instrument_name)

    def product_type(self, product_type_name: str) -> "ODataFilter":
        """Add product type filter.

        Args:
            product_type_name: Product type to filter by

        Returns:
            Self for method chaining
        """
        return self.eq("ProductType", product_type_name)

    def processing_level(self, level: str) -> "ODataFilter":
        """Add processing level filter.

        Args:
            level: Processing level to filter by

        Returns:
            Self for method chaining
        """
        return self.eq("ProcessingLevel", level)

    def online(self, is_online: bool = True) -> "ODataFilter":
        """Add online status filter.

        Args:
            is_online: Whether to filter for online products

        Returns:
            Self for method chaining
        """
        return self.eq("Online", is_online)

    def bbox(self, bbox: BoundingBox) -> "ODataFilter":
        """Add bounding box spatial filter using proper OData.CSC.Intersects syntax.

        Args:
            bbox: Bounding box to filter by

        Returns:
            Self for method chaining
        """
        # Convert bounding box to WKT polygon with SRID
        wkt = f"SRID=4326;POLYGON(({bbox.west} {bbox.south}, {bbox.east} {bbox.south}, {bbox.east} {bbox.north}, {bbox.west} {bbox.north}, {bbox.west} {bbox.south}))"
        condition = f"OData.CSC.Intersects(area=geography'{wkt}')"
        return self._add_expression(condition)

    def temporal(self, temporal_extent: TemporalExtent) -> "ODataFilter":
        """Add temporal filter.

        Args:
            temporal_extent: Temporal extent to filter by

        Returns:
            Self for method chaining
        """
        return self.date_range("ContentDate/Start", temporal_extent.start, temporal_extent.end)

    def and_(self, other: "ODataFilter") -> "ODataFilter":
        """Combine filters with AND operator.

        Args:
            other: Other filter to combine

        Returns:
            New filter with combined expression
        """
        if not self.expression:
            return other
        if not other.expression:
            return self

        combined_expression = f"({self.expression}) and ({other.expression})"
        return ODataFilter(combined_expression)

    def or_(self, other: "ODataFilter") -> "ODataFilter":
        """Combine filters with OR operator.

        Args:
            other: Other filter to combine

        Returns:
            New filter with combined expression
        """
        if not self.expression:
            return other
        if not other.expression:
            return self

        combined_expression = f"({self.expression}) or ({other.expression})"
        return ODataFilter(combined_expression)

    def not_(self) -> "ODataFilter":
        """Negate the filter expression.

        Returns:
            New filter with negated expression
        """
        if not self.expression:
            return self

        negated_expression = f"not ({self.expression})"
        return ODataFilter(negated_expression)

    def add_raw_expression(self, condition: str) -> "ODataFilter":
        """Add a raw expression to the filter.

        This method allows adding complex OData expressions that cannot be
        easily constructed using the standard filter methods.

        Args:
            condition: Raw OData filter expression to add

        Returns:
            Self for method chaining
        """
        return self._add_expression(condition)

    def _add_condition(self, field: str, operator: str, value: Any) -> "ODataFilter":
        """Add a field condition to the filter.

        Args:
            field: Field name
            operator: OData operator
            value: Value to compare

        Returns:
            Self for method chaining
        """
        formatted_value = self._format_value(value)
        condition = f"{field} {operator} {formatted_value}"
        return self._add_expression(condition)

    def _add_expression(self, condition: str) -> "ODataFilter":
        """Add an expression to the filter.

        Args:
            condition: Condition string to add

        Returns:
            Self for method chaining
        """
        if self.expression:
            self.expression += f" and {condition}"
        else:
            self.expression = condition
        return self

    def _format_value(self, value: Any) -> str:
        """Format a value for OData query.

        Args:
            value: Value to format

        Returns:
            Formatted value string
        """
        if isinstance(value, str):
            return f"'{self._escape_string(value)}'"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, datetime):
            return f"'{value.strftime('%Y-%m-%dT%H:%M:%S.%fZ')}'"
        if value is None:
            return "null"
        return str(value)

    def _escape_string(self, value: str) -> str:
        """Escape string value for OData query.

        Args:
            value: String value to escape

        Returns:
            Escaped string
        """
        # Escape single quotes in OData
        return value.replace("'", "''")
