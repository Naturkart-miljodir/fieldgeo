"""OData query building utilities.

This module provides utilities for building OData query strings from
ODataQuery objects, handling URL encoding and parameter construction.
"""

from urllib.parse import quote
from urllib.parse import urlencode

from cdse_download.models.odata import ODataQuery


class ODataQueryBuilder:
    """Builder for OData query strings."""

    @staticmethod
    def build_query_string(query: ODataQuery) -> str:
        """Build OData query string from query object.

        Args:
            query: OData query object

        Returns:
            URL-encoded query string
        """
        params = {}

        # Add filter
        if query.filter:
            params["$filter"] = str(query.filter)

        # Add select
        if query.select:
            params["$select"] = ",".join(query.select)

        # Add expand
        if query.expand:
            params["$expand"] = ",".join(query.expand)

        # Add orderby
        if query.orderby:
            params["$orderby"] = ",".join(query.orderby)

        # Add top
        if query.top is not None:
            params["$top"] = str(query.top)

        # Add skip
        if query.skip is not None:
            params["$skip"] = str(query.skip)

        # Add count
        if query.count:
            params["$count"] = "true"

        # Add custom parameters
        if query.custom_params:
            params.update(query.custom_params)

        return urlencode(params, quote_via=quote)

    @staticmethod
    def build_url(base_url: str, query: ODataQuery) -> str:
        """Build complete URL with query string.

        Args:
            base_url: Base URL for the endpoint
            query: OData query object

        Returns:
            Complete URL with query string
        """
        query_string = ODataQueryBuilder.build_query_string(query)
        return f"{base_url}?{query_string}" if query_string else base_url

    @staticmethod
    def build_product_url(base_url: str, product_id: str) -> str:
        """Build URL for accessing a specific product.

        Args:
            base_url: Base URL for the products endpoint
            product_id: Product identifier

        Returns:
            Complete URL for the product
        """
        # URL encode the product ID without quotes for UUID
        encoded_id = quote(product_id, safe="")
        return f"{base_url}({encoded_id})"
