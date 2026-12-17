"""Emoji utilities for link categorization.

This module provides utilities for categorizing links with appropriate emoji
prefixes based on content type and URL patterns.
"""


def get_link_emoji(url: str, description: str = "") -> str:
    """Get appropriate emoji for a link based on URL and description.

    Args:
        url: The link URL
        description: Optional description/title of the link

    Returns:
        Emoji string or empty string if no category matches

    Examples:
        >>> get_link_emoji("https://example.com/file.zip", "Download archive")
        "📦"

        >>> get_link_emoji("https://example.com/license.html", "License terms")
        "📜"

        >>> get_link_emoji("https://doi.org/10.1000/example", "Citation")
        "🔗"

        >>> get_link_emoji("https://example.com/docs.pdf", "Documentation")
        "📚"
    """
    # Combine URL and description for pattern matching (case-insensitive)
    text_to_check = f"{description} {url}".lower()

    # Priority order: 📦, 📚, 📜, 🔗

    # 1. Archive files (📦) - highest priority
    if url.lower().endswith(".zip"):
        return "📦"

    # 2. Documentation links (📚) - second priority
    doc_patterns = [
        "overview",
        "reference",
        "readable",
        "guide",
        "descriptions",
        "specification",
        "white paper",
        "homepage",
        "archive",
        "summary page",
    ]
    # Check for PDF files
    if url.lower().endswith(".pdf"):
        return "📚"
    # Check for documentation keywords
    if any(pattern in text_to_check for pattern in doc_patterns):
        return "📚"

    # 3. License/Policy links (📜) - third priority
    license_patterns = [
        "license",
        "distribution",
        "terms of use",
        "redistribution",
        "constraints",
        "policy",
    ]
    if any(pattern in text_to_check for pattern in license_patterns):
        return "📜"

    # 4. Citation links (🔗) - lowest priority
    citation_patterns = ["citation"]
    # Check for DOI as standalone word or DOI URLs
    if (
        any(pattern in text_to_check for pattern in citation_patterns)
        or " doi " in text_to_check
        or url.startswith("https://doi.org")
        or "doi.org" in url.lower()
    ):
        return "🔗"

    # No category matches - return empty string
    return ""
