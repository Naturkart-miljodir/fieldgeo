"""Metadata extraction utilities for CDSE data conversions.

This module provides utilities for extracting and converting metadata from
various CDSE data formats, particularly XML-based metadata to JSON format.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from loguru import logger

from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError


class MetadataExtractor:
    """Utility class for extracting metadata from CDSE products."""

    @staticmethod
    def extract_safe_metadata(safe_path: Path) -> dict[str, Any]:
        """Extract metadata from a SAFE archive.

        Args:
            safe_path: Path to SAFE archive directory

        Returns:
            Dictionary containing extracted metadata

        Raises:
            CDSEError: If metadata extraction fails
            CDSEValidationError: If SAFE structure is invalid
        """
        if not safe_path.exists():
            raise CDSEError(f"SAFE archive not found: {safe_path}")

        if not safe_path.is_dir():
            raise CDSEValidationError(f"SAFE path is not a directory: {safe_path}")

        metadata = {}

        try:
            # Extract manifest metadata
            manifest_path = safe_path / "manifest.safe"
            if manifest_path.exists():
                metadata["manifest"] = MetadataExtractor.xml_to_dict(manifest_path)
                logger.debug(f"Extracted manifest metadata from {manifest_path}")

            # Extract MTD metadata files
            metadata["mtd_files"] = {}
            for mtd_file in safe_path.rglob("MTD_*.xml"):
                metadata_key = mtd_file.stem
                metadata["mtd_files"][metadata_key] = MetadataExtractor.xml_to_dict(
                    mtd_file
                )
                logger.debug(f"Extracted {metadata_key} metadata from {mtd_file}")

            # Extract product metadata from specific locations
            metadata.update(
                MetadataExtractor._extract_sentinel_specific_metadata(safe_path)
            )

            # Add file structure information
            metadata["file_structure"] = MetadataExtractor._analyze_safe_structure(
                safe_path
            )

            logger.info(
                f"Successfully extracted metadata from SAFE archive: {safe_path}"
            )
            return metadata

        except Exception as e:
            raise CDSEError(f"Failed to extract SAFE metadata: {e}") from e

    @staticmethod
    def xml_to_dict(xml_path: Path, preserve_attributes: bool = True) -> dict[str, Any]:
        """Convert XML file to dictionary representation.

        Args:
            xml_path: Path to XML file
            preserve_attributes: Whether to preserve XML attributes

        Returns:
            Dictionary representation of XML content

        Raises:
            CDSEError: If XML parsing fails
        """
        try:
            tree = ET.parse(xml_path)  # noqa: S314
            root = tree.getroot()

            result = MetadataExtractor._xml_element_to_dict(root, preserve_attributes)

            # Add XML processing metadata
            result["_xml_metadata"] = {
                "source_file": str(xml_path),
                "root_tag": root.tag,
                "namespace": MetadataExtractor._extract_namespace(root.tag),
                "preserve_attributes": preserve_attributes,
            }

            logger.debug(f"Successfully converted XML to dict: {xml_path}")
            return result

        except ET.ParseError as e:
            raise CDSEError(f"XML parsing error in {xml_path}: {e}") from e
        except Exception as e:
            raise CDSEError(f"Failed to convert XML to dict: {e}") from e

    @staticmethod
    def _xml_element_to_dict(
        element: ET.Element, preserve_attributes: bool = True
    ) -> dict[str, Any]:
        """Convert XML element to dictionary recursively.

        Args:
            element: XML element to convert
            preserve_attributes: Whether to preserve XML attributes

        Returns:
            Dictionary representation of XML element
        """
        result = {}

        # Add attributes if requested
        if preserve_attributes and element.attrib:
            result["@attributes"] = element.attrib

        # Handle element text
        if element.text and element.text.strip():
            # If element has both text and children, store text in special key
            if len(element) > 0:
                result["@text"] = element.text.strip()
            else:
                # Element has only text, return it directly
                return element.text.strip()

        # Process child elements
        children_dict = {}
        for child in element:
            child_name = MetadataExtractor._clean_tag_name(child.tag)
            child_value = MetadataExtractor._xml_element_to_dict(
                child, preserve_attributes
            )

            # Handle multiple children with same tag name
            if child_name in children_dict:
                # Convert to list if not already
                if not isinstance(children_dict[child_name], list):
                    children_dict[child_name] = [children_dict[child_name]]
                children_dict[child_name].append(child_value)
            else:
                children_dict[child_name] = child_value

        result.update(children_dict)

        # If result only contains attributes, return just the attributes
        if len(result) == 1 and "@attributes" in result:
            return result["@attributes"]

        return result

    @staticmethod
    def _clean_tag_name(tag: str) -> str:
        """Clean XML tag name by removing namespace prefix.

        Args:
            tag: XML tag name

        Returns:
            Cleaned tag name
        """
        if "}" in tag:
            return tag.split("}", 1)[1]
        return tag

    @staticmethod
    def _extract_namespace(tag: str) -> str | None:
        """Extract namespace from XML tag.

        Args:
            tag: XML tag name

        Returns:
            Namespace URI or None if no namespace
        """
        if tag.startswith("{") and "}" in tag:
            return tag[1 : tag.index("}")]
        return None

    @staticmethod
    def _extract_sentinel_specific_metadata(safe_path: Path) -> dict[str, Any]:
        """Extract Sentinel-specific metadata from SAFE archive.

        Args:
            safe_path: Path to SAFE archive

        Returns:
            Dictionary with Sentinel-specific metadata
        """
        metadata = {}

        # Determine Sentinel mission from directory name
        safe_name = safe_path.name
        if safe_name.startswith("S1"):
            metadata.update(MetadataExtractor._extract_sentinel1_metadata(safe_path))
        elif safe_name.startswith("S2"):
            metadata.update(MetadataExtractor._extract_sentinel2_metadata(safe_path))
        elif safe_name.startswith("S3"):
            metadata.update(MetadataExtractor._extract_sentinel3_metadata(safe_path))
        elif safe_name.startswith("S5P"):
            metadata.update(MetadataExtractor._extract_sentinel5p_metadata(safe_path))

        return metadata

    @staticmethod
    def _extract_sentinel1_metadata(safe_path: Path) -> dict[str, Any]:
        """Extract Sentinel-1 specific metadata.

        Args:
            safe_path: Path to Sentinel-1 SAFE archive

        Returns:
            Dictionary with Sentinel-1 metadata
        """
        metadata = {"mission": "Sentinel-1"}

        # Look for annotation files
        annotation_dir = safe_path / "annotation"
        if annotation_dir.exists():
            metadata["annotations"] = {}
            for ann_file in annotation_dir.glob("*.xml"):
                metadata["annotations"][ann_file.stem] = MetadataExtractor.xml_to_dict(
                    ann_file
                )

        # Look for calibration data
        calibration_dir = safe_path / "annotation" / "calibration"
        if calibration_dir.exists():
            metadata["calibration"] = {}
            for cal_file in calibration_dir.glob("*.xml"):
                metadata["calibration"][cal_file.stem] = MetadataExtractor.xml_to_dict(
                    cal_file
                )

        return metadata

    @staticmethod
    def _extract_sentinel2_metadata(safe_path: Path) -> dict[str, Any]:
        """Extract Sentinel-2 specific metadata.

        Args:
            safe_path: Path to Sentinel-2 SAFE archive

        Returns:
            Dictionary with Sentinel-2 metadata
        """
        metadata = {"mission": "Sentinel-2"}

        # Look for granule metadata
        granule_dir = safe_path / "GRANULE"
        if granule_dir.exists():
            metadata["granules"] = {}
            for granule in granule_dir.iterdir():
                if granule.is_dir():
                    granule_metadata = {}
                    mtd_file = granule / "MTD_TL.xml"
                    if mtd_file.exists():
                        granule_metadata["tile_metadata"] = (
                            MetadataExtractor.xml_to_dict(mtd_file)
                        )
                    metadata["granules"][granule.name] = granule_metadata

        # Look for auxiliary data
        aux_data_dir = safe_path / "AUX_DATA"
        if aux_data_dir.exists():
            metadata["auxiliary_data"] = {}
            for aux_file in aux_data_dir.glob("*.xml"):
                metadata["auxiliary_data"][aux_file.stem] = (
                    MetadataExtractor.xml_to_dict(aux_file)
                )

        return metadata

    @staticmethod
    def _extract_sentinel3_metadata(safe_path: Path) -> dict[str, Any]:
        """Extract Sentinel-3 specific metadata.

        Args:
            safe_path: Path to Sentinel-3 SAFE archive

        Returns:
            Dictionary with Sentinel-3 metadata
        """
        metadata = {"mission": "Sentinel-3"}

        # Sentinel-3 has different structure - extract NetCDF global attributes
        # This is a placeholder for more specific implementation
        for nc_file in safe_path.rglob("*.nc"):
            try:
                # Note: Would need netcdf4 library for full implementation
                metadata.setdefault("netcdf_files", []).append(
                    str(nc_file.relative_to(safe_path))
                )
            except Exception as e:
                logger.warning(f"Could not process NetCDF file {nc_file}: {e}")

        return metadata

    @staticmethod
    def _extract_sentinel5p_metadata(safe_path: Path) -> dict[str, Any]:
        """Extract Sentinel-5P specific metadata.

        Args:
            safe_path: Path to Sentinel-5P SAFE archive

        Returns:
            Dictionary with Sentinel-5P metadata
        """
        metadata = {"mission": "Sentinel-5P"}

        # Similar to Sentinel-3, Sentinel-5P uses NetCDF format
        for nc_file in safe_path.rglob("*.nc"):
            try:
                metadata.setdefault("netcdf_files", []).append(
                    str(nc_file.relative_to(safe_path))
                )
            except Exception as e:
                logger.warning(f"Could not process NetCDF file {nc_file}: {e}")

        return metadata

    @staticmethod
    def _analyze_safe_structure(safe_path: Path) -> dict[str, Any]:
        """Analyze SAFE archive file structure.

        Args:
            safe_path: Path to SAFE archive

        Returns:
            Dictionary describing file structure
        """
        structure = {
            "total_files": 0,
            "total_size_bytes": 0,
            "directories": [],
            "file_types": {},
            "data_files": [],
        }

        try:
            for item in safe_path.rglob("*"):
                if item.is_file():
                    structure["total_files"] += 1
                    try:
                        size = item.stat().st_size
                        structure["total_size_bytes"] += size

                        # Track file extension
                        ext = item.suffix.lower()
                        structure["file_types"][ext] = (
                            structure["file_types"].get(ext, 0) + 1
                        )

                        # Track data files (images, NetCDF, etc.)
                        if ext in [".jp2", ".tif", ".tiff", ".nc", ".safe"]:
                            structure["data_files"].append(
                                {
                                    "path": str(item.relative_to(safe_path)),
                                    "size_bytes": size,
                                    "extension": ext,
                                }
                            )
                    except Exception:  # noqa: S110
                        # Skip files we can't access
                        pass
                elif item.is_dir():
                    structure["directories"].append(str(item.relative_to(safe_path)))

        except Exception as e:
            logger.warning(f"Error analyzing SAFE structure: {e}")

        return structure

    @staticmethod
    def save_metadata_as_json(metadata: dict[str, Any], output_path: Path) -> None:
        """Save metadata dictionary as JSON file.

        Args:
            metadata: Metadata dictionary to save
            output_path: Path for output JSON file

        Raises:
            CDSEError: If JSON writing fails
        """
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

            logger.info(f"Saved metadata to JSON: {output_path}")

        except Exception as e:
            raise CDSEError(f"Failed to save metadata as JSON: {e}") from e

    @staticmethod
    def extract_product_metadata_summary(metadata: dict[str, Any]) -> dict[str, Any]:
        """Extract key metadata fields for product summary.

        Args:
            metadata: Full metadata dictionary

        Returns:
            Dictionary with key metadata fields
        """
        summary = {}

        # Extract common fields from manifest
        if "manifest" in metadata:
            manifest = metadata["manifest"]
            # Navigate nested structure to find key fields
            if isinstance(manifest, dict):
                summary.update(MetadataExtractor._extract_manifest_summary(manifest))

        # Extract mission-specific fields
        if "mission" in metadata:
            summary["mission"] = metadata["mission"]

        # Extract file structure summary
        if "file_structure" in metadata:
            fs = metadata["file_structure"]
            summary["file_count"] = fs.get("total_files", 0)
            summary["total_size_mb"] = fs.get("total_size_bytes", 0) / (1024 * 1024)
            summary["data_files_count"] = len(fs.get("data_files", []))

        return summary

    @staticmethod
    def _extract_manifest_summary(manifest: dict[str, Any]) -> dict[str, Any]:
        """Extract summary from manifest metadata.

        Args:
            manifest: Manifest metadata dictionary

        Returns:
            Dictionary with manifest summary
        """
        summary = {}

        # This is a simplified extraction - real implementation would depend
        # on the specific structure of SAFE manifest files
        try:
            # Look for common fields in nested structure
            if "metadataSection" in manifest:
                metadata_section = manifest["metadataSection"]
                if isinstance(metadata_section, dict):
                    # Extract product information
                    summary.update(
                        MetadataExtractor._extract_nested_field(
                            metadata_section, "startTime"
                        )
                    )
                    summary.update(
                        MetadataExtractor._extract_nested_field(
                            metadata_section, "stopTime"
                        )
                    )
                    summary.update(
                        MetadataExtractor._extract_nested_field(
                            metadata_section, "platform"
                        )
                    )
                    summary.update(
                        MetadataExtractor._extract_nested_field(
                            metadata_section, "instrument"
                        )
                    )

        except Exception as e:
            logger.debug(f"Could not extract manifest summary: {e}")

        return summary

    @staticmethod
    def _extract_nested_field(data: dict[str, Any], field_name: str) -> dict[str, Any]:
        """Extract field from nested dictionary structure.

        Args:
            data: Dictionary to search
            field_name: Field name to find

        Returns:
            Dictionary with found field or empty dict
        """
        result = {}

        def search_recursive(obj: Any, key: str) -> Any:
            if isinstance(obj, dict):
                if key in obj:
                    return obj[key]
                for value in obj.values():
                    found = search_recursive(value, key)
                    if found is not None:
                        return found
            elif isinstance(obj, list):
                for item in obj:
                    found = search_recursive(item, key)
                    if found is not None:
                        return found
            return None

        found_value = search_recursive(data, field_name)
        if found_value is not None:
            result[field_name] = found_value

        return result
