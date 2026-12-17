"""OData query builders and response models.

This module contains the ODataQuery and ODataResponse classes for building
OData queries and handling API responses.
"""

from dataclasses import dataclass
from dataclasses import field
from typing import Any

from cdse_download.models.odata.filters import ODataFilter
from cdse_download.models.types import CDSEProduct


@dataclass
class ODataQuery:
    """OData query builder with support for all major query options.

    Provides a structured way to build OData queries with proper validation
    and parameter handling.
    """

    filter: ODataFilter | None = None
    select: list[str] | None = None
    expand: list[str] | None = None
    orderby: list[str] | None = None
    top: int | None = None
    skip: int | None = None
    count: bool = False
    custom_params: dict[str, Any] = field(default_factory=dict)

    def with_filter(self, filter_obj: ODataFilter) -> "ODataQuery":
        """Add filter to query.

        Args:
            filter_obj: Filter object

        Returns:
            Self for method chaining
        """
        self.filter = filter_obj
        return self

    def with_select(self, *fields: str) -> "ODataQuery":
        """Add select fields to query.

        Args:
            *fields: Field names to select

        Returns:
            Self for method chaining
        """
        if self.select is None:
            self.select = []
        self.select.extend(fields)
        return self

    def with_expand(self, *relations: str) -> "ODataQuery":
        """Add expand relations to query.

        Args:
            *relations: Relation names to expand

        Returns:
            Self for method chaining
        """
        if self.expand is None:
            self.expand = []
        self.expand.extend(relations)
        return self

    def with_orderby(self, *fields: str) -> "ODataQuery":
        """Add order by fields to query.

        Args:
            *fields: Field names to order by (can include 'asc' or 'desc')

        Returns:
            Self for method chaining
        """
        if self.orderby is None:
            self.orderby = []
        self.orderby.extend(fields)
        return self

    def with_top(self, count: int) -> "ODataQuery":
        """Add top (limit) to query.

        Args:
            count: Maximum number of results

        Returns:
            Self for method chaining
        """
        self.top = count
        return self

    def with_skip(self, count: int) -> "ODataQuery":
        """Add skip (offset) to query.

        Args:
            count: Number of results to skip

        Returns:
            Self for method chaining
        """
        self.skip = count
        return self

    def with_count(self, include_count: bool = True) -> "ODataQuery":
        """Add count option to query.

        Args:
            include_count: Whether to include count in response

        Returns:
            Self for method chaining
        """
        self.count = include_count
        return self

    def with_custom_param(self, key: str, value: Any) -> "ODataQuery":
        """Add custom parameter to query.

        Args:
            key: Parameter name
            value: Parameter value

        Returns:
            Self for method chaining
        """
        self.custom_params[key] = value
        return self


@dataclass
class ODataResponse:
    """Base OData response structure.

    Represents the common structure of OData API responses including
    metadata and navigation information.
    """

    context: str | None = None
    count: int | None = None
    next_link: str | None = None

    @property
    def has_more(self) -> bool:
        """Check if there are more results available."""
        return self.next_link is not None


@dataclass
class ProductsResponse(ODataResponse):
    """OData products response structure.

    Represents the response from the Products endpoint with product data
    and pagination information.
    """

    products: list[CDSEProduct] = field(default_factory=list)
    total_count: int | None = None

    @property
    def product_count(self) -> int:
        """Get the number of products in this response."""
        return len(self.products)

    @property
    def has_products(self) -> bool:
        """Check if response contains products."""
        return len(self.products) > 0
