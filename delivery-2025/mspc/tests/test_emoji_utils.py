"""Tests for emoji utilities module."""

from mspc.emoji_utils import get_link_emoji


class TestEmojiUtils:
    """Test cases for emoji utility functions."""

    def test_get_link_emoji_archive_files(self):
        """Test archive file emoji (📦) - highest priority."""
        # ZIP files should get archive emoji
        assert (
            get_link_emoji("https://example.com/data.zip", "Download package") == "📦"
        )
        assert get_link_emoji("https://example.com/archive.ZIP", "Archive") == "📦"

        # ZIP wins over other patterns due to priority
        assert (
            get_link_emoji("https://example.com/license.zip", "License archive") == "📦"
        )
        assert (
            get_link_emoji("https://example.com/guide.zip", "Documentation archive")
            == "📦"
        )

    def test_get_link_emoji_documentation(self):
        """Test documentation emoji (📚) - second priority."""
        # PDF files should get documentation emoji
        assert get_link_emoji("https://example.com/docs.pdf", "Documentation") == "📚"
        assert get_link_emoji("https://example.com/guide.PDF", "User guide") == "📚"

        # Documentation keywords should get documentation emoji
        assert get_link_emoji("https://example.com/overview", "Overview guide") == "📚"
        assert get_link_emoji("https://example.com/reference", "API reference") == "📚"
        assert get_link_emoji("https://example.com/readable", "Readable format") == "📚"
        assert get_link_emoji("https://example.com/guide", "User guide") == "📚"
        assert (
            get_link_emoji("https://example.com/descriptions", "Dataset descriptions")
            == "📚"
        )
        assert (
            get_link_emoji("https://example.com/specification", "API specification")
            == "📚"
        )
        assert (
            get_link_emoji("https://example.com/whitepaper", "Research white paper")
            == "📚"
        )
        assert (
            get_link_emoji("https://example.com/homepage", "Dataset homepage") == "📚"
        )
        assert (
            get_link_emoji("https://example.com/archive", "Archive information page")
            == "📚"
        )
        assert (
            get_link_emoji("https://example.com/summary", "Summary page for dataset")
            == "📚"
        )

        # Case insensitive matching
        assert get_link_emoji("https://example.com/test", "OVERVIEW Guide") == "📚"
        assert (
            get_link_emoji("https://example.com/test", "White Paper research") == "📚"
        )

    def test_get_link_emoji_license_policy(self):
        """Test license/policy emoji (📜) - third priority."""
        # License and policy keywords should get license emoji
        assert (
            get_link_emoji("https://example.com/license.html", "License terms") == "📜"
        )
        assert (
            get_link_emoji("https://example.com/distribution", "Distribution policy")
            == "📜"
        )
        assert get_link_emoji("https://example.com/terms", "Terms of use") == "📜"
        assert (
            get_link_emoji("https://example.com/redistribution", "Redistribution rules")
            == "📜"
        )
        assert (
            get_link_emoji("https://example.com/constraints", "Usage constraints")
            == "📜"
        )
        assert get_link_emoji("https://example.com/policy", "Data policy") == "📜"

        # Case insensitive matching
        assert get_link_emoji("https://example.com/test", "LICENSE information") == "📜"
        assert get_link_emoji("https://example.com/test", "Terms Of Use") == "📜"

    def test_get_link_emoji_citation(self):
        """Test citation emoji (🔗) - lowest priority."""
        # Citation keywords should get citation emoji
        assert get_link_emoji("https://example.com/citation", "Citation info") == "🔗"
        assert (
            get_link_emoji("https://example.com/cite", "How to citation this dataset")
            == "🔗"
        )

        # DOI URLs should get citation emoji
        assert get_link_emoji("https://doi.org/10.1000/example", "Dataset DOI") == "🔗"
        assert (
            get_link_emoji("https://dx.doi.org/10.1000/example", "Publication") == "🔗"
        )

        # DOI as standalone word in description
        assert get_link_emoji("https://example.com/link", "Find the DOI here") == "🔗"
        assert (
            get_link_emoji("https://example.com/page", "Dataset doi information")
            == "🔗"
        )

        # DOI in URL domain
        assert (
            get_link_emoji("https://some.doi.org/path", "Dataset publication") == "🔗"
        )

    def test_get_link_emoji_priority_system(self):
        """Test priority system: 📦 > 📚 > 📜 > 🔗."""
        # Archive (📦) wins over everything
        assert (
            get_link_emoji(
                "https://example.com/license-docs.zip", "License documentation archive"
            )
            == "📦"
        )
        assert (
            get_link_emoji(
                "https://example.com/citation-guide.zip", "Citation guide archive"
            )
            == "📦"
        )

        # Documentation (📚) wins over license and citation
        assert (
            get_link_emoji(
                "https://example.com/license-guide.pdf", "License guide document"
            )
            == "📚"
        )
        assert (
            get_link_emoji(
                "https://doi.org/10.1000/guide", "Citation guide specification"
            )
            == "📚"
        )

        # License (📜) wins over citation
        assert (
            get_link_emoji(
                "https://example.com/citation-license.html", "Citation and license info"
            )
            == "📜"
        )
        assert get_link_emoji("https://doi.org/10.1000/license", "License DOI") == "📜"

    def test_get_link_emoji_no_match(self):
        """Test that unmatched links return empty string."""
        assert get_link_emoji("https://example.com/random", "Random link") == ""
        assert get_link_emoji("https://example.com/data.txt", "Text file") == ""
        assert get_link_emoji("https://example.com/image.jpg", "Image file") == ""
        assert get_link_emoji("https://example.com/page", "") == ""

    def test_get_link_emoji_empty_inputs(self):
        """Test edge cases with empty inputs."""
        assert get_link_emoji("", "") == ""
        assert get_link_emoji("https://example.com", "") == ""
        assert get_link_emoji("", "Some description") == ""

    def test_get_link_emoji_case_insensitive(self):
        """Test that pattern matching is case insensitive."""
        # Test various case combinations
        assert get_link_emoji("https://example.com/LICENSE", "license") == "📜"
        assert get_link_emoji("https://example.com/License", "LICENSE") == "📜"
        assert get_link_emoji("https://example.com/GUIDE.PDF", "guide") == "📚"
        assert get_link_emoji("https://example.com/Data.ZIP", "ARCHIVE") == "📦"
        assert get_link_emoji("https://DOI.ORG/example", "citation") == "🔗"

    def test_get_link_emoji_url_and_description_combination(self):
        """Test that both URL and description are checked for patterns."""
        # Pattern in URL only
        assert (
            get_link_emoji("https://example.com/license.html", "Random description")
            == "📜"
        )

        # Pattern in description only
        assert (
            get_link_emoji("https://example.com/random", "License information") == "📜"
        )

        # Pattern in both (should still work)
        assert (
            get_link_emoji("https://example.com/license.html", "License terms") == "📜"
        )

        # Different patterns in URL vs description (priority should apply)
        assert (
            get_link_emoji("https://example.com/citation", "License policy") == "📜"
        )  # License wins
        assert (
            get_link_emoji("https://example.com/guide.zip", "Citation info") == "📦"
        )  # ZIP wins

    def test_get_link_emoji_real_world_examples(self):
        """Test with real-world STAC catalog examples."""
        # Real archive examples
        assert (
            get_link_emoji(
                "https://planetarycomputer.microsoft.com/dataset/landsat-8-c2-l2.zip",
                "Download complete dataset",
            )
            == "📦"
        )

        # Real documentation examples
        assert (
            get_link_emoji(
                "https://docs.microsoft.com/azure/planetary-computer/overview",
                "Platform overview documentation",
            )
            == "📚"
        )
        assert (
            get_link_emoji(
                "https://stacspec.org/en/about/stac-spec/", "STAC specification guide"
            )
            == "📚"
        )
        assert (
            get_link_emoji(
                "https://radiantearth.github.io/stac-browser/", "STAC browser guide"
            )
            == "📚"
        )

        # Real license examples
        assert (
            get_link_emoji(
                "https://creativecommons.org/licenses/by/4.0/",
                "Creative Commons license",
            )
            == "📜"
        )
        assert (
            get_link_emoji(
                "https://www.usgs.gov/legal/policies_notices.html",
                "USGS terms of use and policy",
            )
            == "📜"
        )

        # Real citation examples
        assert (
            get_link_emoji(
                "https://doi.org/10.5066/P9OGBGM6", "Dataset digital object identifier"
            )
            == "🔗"
        )
        assert (
            get_link_emoji(
                "https://www.nature.com/articles/s41597-021-00982-6",
                "Citation information for this dataset",
            )
            == "🔗"
        )

    def test_get_link_emoji_whitespace_patterns(self):
        """Test patterns with various whitespace scenarios."""
        # Patterns with extra whitespace
        assert (
            get_link_emoji("https://example.com/test", "  license   information  ")
            == "📜"
        )
        assert get_link_emoji("https://example.com/test", "\twhite paper\n") == "📚"
        assert (
            get_link_emoji("https://example.com/test", "dataset  doi  information")
            == "🔗"
        )

        # Multi-word patterns
        assert get_link_emoji("https://example.com/test", "terms of use policy") == "📜"
        assert (
            get_link_emoji("https://example.com/test", "white paper documentation")
            == "📚"
        )

    def test_get_link_emoji_none_values(self):
        """Test edge cases with None-like values."""
        # Empty description (should default to empty string)
        assert get_link_emoji("https://example.com/data.zip") == "📦"
        assert get_link_emoji("https://example.com/docs.pdf") == "📚"

    def test_get_link_emoji_special_characters(self):
        """Test URLs and descriptions with special characters."""
        # URLs with query parameters and fragments - extensions only match at end of URL base
        assert (
            get_link_emoji(
                "https://example.com/data.zip", "Download archive with special chars &!"
            )
            == "📦"
        )
        assert (
            get_link_emoji("https://example.com/docs.pdf", "Documentation section #2")
            == "📚"
        )

        # Descriptions with special characters
        assert (
            get_link_emoji("https://example.com/test", "License & distribution terms")
            == "📜"
        )
        assert (
            get_link_emoji(
                "https://example.com/test", "Overview/reference documentation"
            )
            == "📚"
        )

    def test_get_link_emoji_multiple_extensions(self):
        """Test files with multiple extensions or complex paths."""
        # Double extensions
        assert get_link_emoji("https://example.com/backup.tar.zip", "Archive") == "📦"
        assert (
            get_link_emoji("https://example.com/manual.en.pdf", "Documentation") == "📚"
        )

        # Complex paths
        assert (
            get_link_emoji(
                "https://cdn.example.com/v1/downloads/dataset_2024.zip",
                "Latest dataset",
            )
            == "📦"
        )
        assert (
            get_link_emoji(
                "https://api.example.com/docs/v2/reference.pdf", "API documentation"
            )
            == "📚"
        )

    def test_get_link_emoji_pattern_boundaries(self):
        """Test pattern matching behavior with word boundaries."""
        # Current implementation uses substring matching, so these DO match partial words
        assert (
            get_link_emoji("https://example.com/test", "sublicense agreement") == "📜"
        )  # "license" in "sublicense"
        assert (
            get_link_emoji("https://example.com/test", "reguide process") == "📚"
        )  # "guide" in "reguide"
        assert (
            get_link_emoji("https://example.com/test", "overcitation issue") == "🔗"
        )  # "citation" in "overcitation"

        # Also matches when patterns appear as separate words
        assert (
            get_link_emoji("https://example.com/test", "license agreement") == "📜"
        )  # "license" as word
        assert (
            get_link_emoji("https://example.com/test", "user guide") == "📚"
        )  # "guide" as word
        assert (
            get_link_emoji("https://example.com/test", "citation needed") == "🔗"
        )  # "citation" as word
