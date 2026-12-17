# Configuration Files

## Directory Structure

```
configs/
├── datasets/                      # Dataset-specific configurations
│   ├── ano/                       # ANO dataset configs
│   ├── natur_i_vern/             # Protected areas configs
│   ├── sallir/                   # Sallir dataset configs
│   │   ├── fjell/                # Mountain area variants
│   │   └── lavland/              # Lowland variants
│   ├── md_naturtyper/            # MD naturtyper configs
│   └── aoi/                      # Area of Interest definitions
│       └── areas_of_interest.yaml
├── nin_version_conversion/       # NiN 2.3 ↔ 3.0 lookup tables
│   ├── nin23_to_nin3_grunntype.json
│   └── nin3_to_nin23_grunntype.json
├── nin_mapping_unit_conversion/  # KLE mapping conversions
│   ├── nin_2_3_b_code_to_grunntype_full.json
│   ├── nin_2_3_c_code_to_grunntype_full.json
│   ├── nin_2_3_d_code_to_grunntype_full.json
│   └── nin_2_3_e_code_to_grunntype_full.json
├── merged_schema.yaml            # Standardized output schema
└── 20250912_nin_natursystem_hierarchy.json  # NiN 3.0 hierarchy
```

## File Descriptions

### Dataset Configurations (`datasets/`)

Individual YAML files defining how to process each raw dataset:

- **Column mappings** - Map source columns to standardized schema
- **Quality filters** - Define data quality criteria and filtering rules
- **Preprocessing** - Geometry fixing, NiN code validation
- **Paths** - Raw input and processed output locations

**Example config structure:**
```yaml
dataset_name: "ano_filtered"
spatial_type: "polygon"
nin_version: "NiN3.0"
raw_dataset_path: "/path/to/raw.gpkg"
processed_save_path: "data/processed/output.gpkg"
column_mappings:
  polygon_id_column: "objid"
  nin_code_column: "naturtype"
quality_filters:
  - name: "min_area_filter"
    condition: "area >= 250"
```

Create new configs using: `nin-tools create-config DATASET_NAME`

### Areas of Interest (`aoi/areas_of_interest.yaml`)

Defines spatial extents for subsetting datasets:

```yaml
fjell-project-AOI:
  "20250911-lavland":
    path: "/path/to/lavland_aoi.gpkg"
  "20250911-fjell":
    path: "/path/to/fjell_aoi.gpkg"
```

Used by `nin-tools filter-by-aoi` command.

### NiN Version Conversion (`nin_version_conversion/`)

Bidirectional lookup tables for translating between NiN classification versions:

- `nin23_to_nin3_grunntype.json` - NiN 2.3 → NiN 3.0 mappings
- `nin3_to_nin23_grunntype.json` - NiN 3.0 → NiN 2.3 mappings

Format: `{"source_code": ["target_code1", "target_code2"]}`

### Mapping Unit Conversion (`nin_mapping_unit_conversion/`)

Converts NiN 2.3 KLE codes (kartleggingsenheter) to NiN 3.0 grunntyper:

- B-codes (basistyper)
- C-codes (kombinasjonstyper)
- D-codes (detaljtyper)
- E-codes (elementtyper)

Generated from NiN code API and expert mappings.

### Merged Schema (`merged_schema.yaml`)

Defines standardized column structure for harmonized datasets:

- Required columns: `polygon_id`, `nin_code`, `geometry`
- Optional columns: `nin_coverage`, `nin_uncertainty`, `quality`, `survey_date`
- CRS: EPSG:25833 (UTM 33N)
- Quality control thresholds and preprocessing settings

### NiN Hierarchy (`20250912_nin_natursystem_hierarchy.json`)

Complete NiN 3.0 classification hierarchy including:
- Hovedtyper (main types)
- Grunntyper (basic types)
- Relationships and metadata

Used for code validation and hierarchical analysis.

## Adding New Datasets

1. Create YAML config in `datasets/DATASET_NAME/` directory
2. Define column mappings to match raw dataset structure
3. Add quality filters and preprocessing options
4. Run: `nin-tools validate-config configs/datasets/DATASET_NAME/config.yaml`
5. Process: `nin-tools preprocess-raw-dataset configs/datasets/DATASET_NAME/config.yaml`

See existing configs in `datasets/ano/` or `datasets/natur_i_vern/` for examples.