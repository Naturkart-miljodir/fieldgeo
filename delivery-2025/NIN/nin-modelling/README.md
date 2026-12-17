# NiN Modelling

Toolkit for harmonizing heterogeneous Norwegian Nature Types (Natur i Norge; NiN) datasets into standardized formats for machine learning and spatial analysis.

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/) package manager.

```bash
uv sync
```

## Data Requirements

### Input
- **Format**: GeoPackage (.gpkg)
- **CRS**: EPSG:25833 (UTM Zone 33N) recommended
- **Required columns**: Geometry, polygon/point ID, NiN classification code
- **Optional columns**: Coverage/confidence, survey date, quality assessment

### Output
Harmonized datasets follow a standardized schema (see `configs/merged_schema.yaml`):

| Column | Type | Required | Description |
|--------|------|----------|-------------|
| `dataset_id` | string | yes | Source dataset identifier |
| `polygon_id` | string | yes | Unique ID (prefixed with dataset_id) |
| `nin_code` | string | yes | NiN 3.0 classification code |
| `nin_coverage` | float | no | Estimated NiN class coverage percentage in field polygon (0-100) |
| `nin_uncertainty` | string | no | Field-based estimated classification uncertainty (Obs: dataset-specific / must be adapted to dataset conventions) |
| `quality` | string | no | Field-based estimated polygon quality (Obs: dataset-specific / must be adapted to dataset conventions) |
| `survey_date` | datetime | no | Survey date |
| `geometry` | geometry | yes | Polygon geometry (Point or polygon) |

## CLI Reference

All commands available via `nin-tools`. Run `nin-tools COMMAND --help` for detailed options.

### preprocess-raw-dataset
Harmonize a raw NiN dataset using a YAML configuration file.

```bash
nin-tools preprocess-raw-dataset CONFIG_PATH [OPTIONS]
  --override-output-dir PATH   Override output directory
  --validate-only              Only validate config, don't process
  -v, --verbose                Verbose output
```

### analyze-dataset
Generate statistics and quality reports for a dataset.

```bash
nin-tools analyze-dataset DATASET_PATH [OPTIONS]
  -o, --output-dir PATH        Report output directory
  -n, --dataset-name NAME      Dataset name for reports
  -p, --report-prefix PREFIX   Report filename prefix
  --no-report                  Skip markdown report generation
  -v, --verbose
```

### create-ml-dataset
Create an ML-ready dataset from one or more harmonized datasets.

```bash
nin-tools create-ml-dataset PATHS... -o OUTPUT_PATH [OPTIONS]
  -n, --dataset-names NAME     Names for each dataset (repeat for each)
  -s, --summary-path PATH      Path for hovedtyper summary CSV
  -e, --encoding [none|one_hot]  Encoding method (default: one_hot)
  --min-class-count N          Minimum observations per class for one-hot
  --resolve-overlaps           Auto-resolve overlapping geometries
  --overlap-strategy [keep_larger|keep_first|dataset_priority]
  --dissolve-adjacent          Dissolve adjacent same-class polygons
  --no-geometry                Output CSV without geometry
  --included-nin-types TYPES   Comma-separated NiN types to include
  -v, --verbose
```

### validate-dataset
Validate geometry, NiN codes, and detect overlaps in ML-ready datasets.

```bash
nin-tools validate-dataset DATASET_PATH [OPTIONS]
  --fix-geometries/--no-fix-geometries  Fix invalid geometries (default: yes)
  -o, --output-path PATH       Save fixed dataset
  --report-dir PATH            Validation report directory
  --min-overlap-area FLOAT     Minimum overlap area in m² (default: 0.01)
  --no-report                  Skip report generation
  -v, --verbose
```

### filter-by-aoi
Filter dataset by Area of Interest.

```bash
nin-tools filter-by-aoi CONFIG_PATH AOI_PROJECT_KEY AOI_VERSION [OPTIONS]
  -w, --within-aoi-path PATH   Output path for data within AOI
  -o, --outside-aoi-path PATH  Output path for data outside AOI
  --use-raw                    Use raw dataset instead of processed
  -p, --predicate [intersects|within|contains]  Spatial predicate
  -v, --verbose
```

### create-config / validate-config
```bash
nin-tools create-config DATASET_NAME [-o OUTPUT_DIR] [-t point|polygon]
nin-tools validate-config CONFIG_PATH
```

## Configuration Reference

Dataset configurations are YAML files in `configs/datasets/`. Full reference:

```yaml
# Required fields
dataset_name: "my_dataset"
spatial_type: "polygon"          # or "point"
nin_version: "NiN3.0"            # or "NiN2.3" (will be converted to 3.0)
raw_dataset_path: "/path/to/raw.gpkg"
processed_save_path: "/path/to/processed.gpkg"

# Column mappings (source_column: target_column)
column_mappings:
  original_id: polygon_id        # Required
  naturtype: nin_code            # Required
  geometry: geometry             # Required
  dekning: nin_coverage          # Optional
  dato: survey_date              # Optional

# Quality filters (applied before column mapping)
quality_filters:
  # Condition-based filters (pandas query syntax)
  - name: "remove_no_nin_code"
    description: "Remove entries without NiN code"
    condition: "naturtype.notna()"

  - name: "coverage_threshold"
    description: "Keep coverage >= 50%"
    condition: "dekning >= 50"

  - name: "exclude_status"
    description: "Exclude rejected records"
    condition: "status != 3"

  # Method-based filters
  - name: "remove_duplicates"
    method: drop_duplicates
    subset: [polygon_id]

  - name: "remove_multi_class"
    method: remove_multi_class   # Removes entries with '|' in nin_code

  - name: "exclude_groups"
    method: exclude_hovedtypegruppe
    exclude_values: ["L", "M"]

  - name: "exclude_patterns"
    method: exclude_kartleggingsenhet_pattern
    exclude_patterns: ["I1", "I2"]

# Preprocessing options
preprocessing:
  fix_geometries: true           # Fix invalid geometries via make_valid()
  validate_nin_codes: true       # Validate/fix codes against NiN 3.0 hierarchy

  spatial_deduplication:
    enabled: true
    strategy: "single_class_only"      # Keep only single-class geometries
           # or "keep_first_occurrence" # Keep first by sort order
    sort_by: ["survey_date"]           # For keep_first_occurrence
    ascending: false

  point_to_polygon:
    buffer_radius: 8.92          # Buffer radius in meters

  code_preprocessing:
    remove_prefix: "NIN-"        # Remove prefix before processing
    convert_kle_format: true     # Convert KLE codes to grunntyper

# Postprocessing (after all other steps)
postprocessing:
  merge_classes:                 # Merge ecologically similar classes
    - ["NA-TE05", "NA-VE01"]     # Result: "NA-TE05|NA-VE01"
    - ["NA-L4", "NA-L5", "NA-L6"]
```

## Processing Pipeline

```
Raw Dataset (.gpkg)
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│  PREPROCESSING (preprocess-raw-dataset)                      │
│  1. Fix geometries (if enabled)                              │
│  2. Apply quality filters                                    │
│  3. Map columns to standard schema                           │
│  4. Spatial deduplication (if enabled)                       │
│  5. Convert NiN 2.3 → 3.0 (if source is 2.3)                │
│  6. Validate NiN codes (if enabled)                          │
│  7. Convert points to polygons (if point data)               │
│  8. Remove multi-class assignments (if configured)           │
│  9. Merge classes (postprocessing, if configured)            │
└──────────────────────────────────────────────────────────────┘
       │
       ▼
Harmonized Dataset (.gpkg)
       │
       ├──► [filter-by-aoi] ──► Spatially filtered subset
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│  ML PREPARATION (create-ml-dataset)                          │
│  1. Load one or more harmonized datasets                     │
│  2. Add source tracking columns                              │
│  3. Resolve overlaps (if enabled)                            │
│  4. Apply one-hot encoding (if enabled)                      │
│  5. Filter by minimum class count (if specified)             │
│  6. Dissolve adjacent polygons (if enabled)                  │
└──────────────────────────────────────────────────────────────┘
       │
       ▼
ML-Ready Dataset (.gpkg or .csv)
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│  VALIDATION (validate-dataset)                               │
│  - Geometry validity check                                   │
│  - NiN code validation                                       │
│  - Missing observation detection                             │
│  - Overlap detection and analysis                            │
└──────────────────────────────────────────────────────────────┘
```

## NiN Version Conversion

The toolkit converts NiN 2.3 codes to NiN 3.0 using lookup tables in `configs/`:

- **Grunntype conversion**: `nin_version_conversion/nin23_to_nin3_grunntype.json`
- **KLE mapping units**: `nin_mapping_unit_conversion/nin_2_3_[b|c|d|e]_code_to_grunntype_full.json`
- **Hierarchy validation**: `20250912_nin_natursystem_hierarchy.json`

Conversion handles:
- Direct grunntype mappings (e.g., `T4-1` → `NA-TC01`)
- KLE codes at different scales (B, C, D, E codes)
- Multi-class expansions (one code → multiple hovedtyper)

## Project Structure

```
nin-modelling/
├── nin_tools/                    # Core Python package
│   ├── cli.py                    # CLI entry point
│   ├── dataset_harmonizer.py     # Harmonization logic
│   ├── dataset_merger.py         # Dataset merging
│   ├── dataset_validator.py      # Validation checks
│   ├── dataset_statistics.py     # Statistical analysis
│   ├── spatial_filter.py         # AOI filtering
│   ├── nin_conversions.py        # NiN 2.3 ↔ 3.0 conversion
│   ├── nin_code_validator.py     # Code validation
│   ├── config_validator.py       # Config validation
│   └── file_utils.py             # File I/O utilities
├── configs/
│   ├── datasets/                 # Dataset-specific configs
│   │   └── aoi/                  # Area of Interest definitions
│   ├── nin_version_conversion/   # NiN 2.3 → 3.0 lookup tables
│   ├── nin_mapping_unit_conversion/  # KLE code mappings
│   ├── merged_schema.yaml        # Output schema + config reference
│   └── 20250912_nin_natursystem_hierarchy.json
├── tests/                        # Test suite
├── data/                         # Generated reports (gitignored)
│   ├── harmonization_reports/
│   ├── validation_reports/
│   ├── merging_reports/
│   └── harmonized_dataset_statistics/
└── pyproject.toml
```

## Development

```bash
uv sync                    # Install dependencies
uv run pytest              # Run tests (72 tests)
uv run ruff check .        # Lint
uv run ruff format .       # Format
uv run mypy nin_tools/     # Type check
```
