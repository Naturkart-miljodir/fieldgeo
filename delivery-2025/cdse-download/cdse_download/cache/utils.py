"""Utility functions for cache key generation and management."""

import hashlib
import json
import re
from typing import Any
from urllib.parse import parse_qs
from urllib.parse import urlencode
from urllib.parse import urlparse


def cache_key_for_request(
    method: str,
    url: str,
    params: dict[str, Any] | None = None,
    json_data: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    ignore_params: list[str] | None = None,
) -> str:
    """Generate a cache key for an HTTP request.

    Args:
        method: HTTP method (GET, POST, etc.)
        url: Request URL
        params: Query parameters
        json_data: JSON request body
        headers: Request headers (only certain headers are included)
        ignore_params: Parameters to ignore when generating cache key

    Returns:
        Cache key string
    """
    # Normalize method
    method = method.upper()

    # Parse URL and normalize
    parsed = urlparse(url)
    base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

    # Combine URL params with explicit params
    all_params = {}
    if parsed.query:
        all_params.update(parse_qs(parsed.query, keep_blank_values=True))

    if params:
        # Flatten lists for consistency
        for key, value in params.items():
            if isinstance(value, list):
                all_params[key] = value
            else:
                all_params[key] = [str(value)]

    # Remove ignored parameters
    if ignore_params:
        for param in ignore_params:
            all_params.pop(param, None)

    # Sort parameters for consistency
    if all_params:
        query_string = urlencode(sorted(all_params.items()), doseq=True)
        normalized_url = f"{base_url}?{query_string}"
    else:
        normalized_url = base_url

    # Build cache key components
    key_parts = [method, normalized_url]

    # Add JSON body if present (for POST requests)
    if json_data:
        # Sort keys for consistent serialization
        json_str = json.dumps(json_data, sort_keys=True, separators=(",", ":"))
        key_parts.append(f"body:{json_str}")

    # Add relevant headers (only cache-relevant ones)
    if headers:
        cache_relevant_headers = {}
        for header_name in ["accept", "content-type", "authorization"]:
            if header_name in headers:
                cache_relevant_headers[header_name] = headers[header_name]
            # Also check case-insensitive
            for h_name, h_value in headers.items():
                if h_name.lower() == header_name:
                    cache_relevant_headers[header_name] = h_value
                    break

        if cache_relevant_headers:
            headers_str = json.dumps(cache_relevant_headers, sort_keys=True)
            key_parts.append(f"headers:{headers_str}")

    # Join parts and hash for consistent length
    cache_key = "|".join(key_parts)
    return hashlib.sha256(cache_key.encode()).hexdigest()


def cache_key_for_odata_query(
    endpoint: str,
    collection: str | None = None,
    filters: list[str] | None = None,
    select: list[str] | None = None,
    orderby: str | None = None,
    top: int | None = None,
    skip: int | None = None,
    **kwargs: Any,
) -> str:
    """Generate cache key for OData query.

    Args:
        endpoint: OData endpoint URL
        collection: Collection name
        filters: OData filter conditions
        select: Fields to select
        orderby: Order by clause
        top: Number of records to return
        skip: Number of records to skip
        **kwargs: Additional OData parameters

    Returns:
        Cache key string
    """
    # Build OData URL
    url_parts = [endpoint.rstrip("/")]
    if collection:
        url_parts.append(collection)

    url = "/".join(url_parts)

    # Build OData parameters
    params = {}

    if filters:
        params["$filter"] = " and ".join(filters)

    if select:
        params["$select"] = ",".join(select)

    if orderby:
        params["$orderby"] = orderby

    if top is not None:
        params["$top"] = str(top)

    if skip is not None:
        params["$skip"] = str(skip)

    # Add any additional parameters
    for key, value in kwargs.items():
        if value is not None:
            params[key] = str(value)

    return cache_key_for_request("GET", url, params=params)


def cache_key_for_stac_search(
    endpoint: str,
    collections: list[str] | None = None,
    bbox: list[float] | None = None,
    datetime_filter: str | None = None,
    query: dict[str, Any] | None = None,
    limit: int | None = None,
    **kwargs: Any,
) -> str:
    """Generate cache key for STAC search query.

    Args:
        endpoint: STAC search endpoint URL
        collections: Collection IDs
        bbox: Bounding box
        datetime_filter: Datetime filter
        query: Query object
        limit: Result limit
        **kwargs: Additional search parameters

    Returns:
        Cache key string
    """
    # Build search parameters
    search_params = {}

    if collections:
        search_params["collections"] = collections

    if bbox:
        search_params["bbox"] = bbox

    if datetime_filter:
        search_params["datetime"] = datetime_filter

    if query:
        search_params["query"] = query

    if limit is not None:
        search_params["limit"] = limit

    # Add additional parameters
    search_params.update(
        {key: value for key, value in kwargs.items() if value is not None}
    )

    # For STAC search, we typically use POST, so include as JSON body
    return cache_key_for_request("POST", endpoint, json_data=search_params)


def clean_cache_key(key: str) -> str:
    """Clean and normalize cache key for safe filename usage.

    Args:
        key: Raw cache key

    Returns:
        Cleaned cache key safe for filesystem
    """
    # Remove any characters that might be problematic for filenames
    cleaned = re.sub(r"[^\w\-_.]", "", key)

    # Limit length and ensure it's not empty
    if len(cleaned) > 200:
        # If too long, take first part and hash suffix
        prefix = cleaned[:150]
        suffix_hash = hashlib.sha256(cleaned[150:].encode()).hexdigest()[:10]
        cleaned = f"{prefix}_{suffix_hash}"

    return cleaned or "empty_key"


def extract_cache_category(url: str) -> str:
    """Extract cache category from URL.

    Args:
        url: Request URL

    Returns:
        Cache category string
    """
    url_lower = url.lower()

    # Determine category based on URL patterns
    if "/odata/" in url_lower:
        return "odata"
    if "/stac/" in url_lower:
        if "/collections" in url_lower:
            return "collections"
        if "/search" in url_lower:
            return "stac"
        return "stac"
    if "/collections" in url_lower:
        return "collections"
    return "general"


def should_cache_response(
    status_code: int,
    headers: dict[str, str] | None = None,
    content_length: int | None = None,
) -> bool:
    """Determine if a response should be cached.

    Args:
        status_code: HTTP status code
        headers: Response headers
        content_length: Content length in bytes

    Returns:
        True if response should be cached
    """
    # Only cache successful responses
    if status_code != 200:
        return False

    # Check cache control headers
    if headers:
        cache_control = headers.get("cache-control", "").lower()
        if "no-cache" in cache_control or "no-store" in cache_control:
            return False

        # Don't cache if explicitly marked as private
        if "private" in cache_control:
            return False

    # Don't cache very large responses (>10MB)
    return not (content_length and content_length > 10 * 1024 * 1024)


def get_response_ttl(
    headers: dict[str, str] | None = None,
    default_ttl: int = 3600,
    category: str = "general",
) -> int:
    """Get TTL for response based on headers and category.

    Args:
        headers: Response headers
        default_ttl: Default TTL in seconds
        category: Cache category

    Returns:
        TTL in seconds
    """
    # Category-specific defaults
    category_ttls = {
        "collections": 86400,  # 24 hours - collections don't change often
        "odata": 1800,  # 30 minutes - product data changes more frequently
        "stac": 1800,  # 30 minutes - search results change
        "general": 3600,  # 1 hour - general default
    }

    base_ttl = category_ttls.get(category, default_ttl)

    # Check for cache control headers
    if headers:
        cache_control = headers.get("cache-control", "")

        # Look for max-age directive
        for directive in cache_control.split(","):
            directive = directive.strip()
            if directive.startswith("max-age="):
                try:
                    return int(directive.split("=")[1])
                except (ValueError, IndexError):
                    pass

    return base_ttl
