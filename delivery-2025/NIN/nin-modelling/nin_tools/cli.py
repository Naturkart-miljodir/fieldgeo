"""
Command Line Interface for nin-tools.

This module provides CLI commands for processing NiN datasets with individual
config files per dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click
import geopandas as gpd
import pandas as pd
import yaml

from .config_validator import ConfigValidator
from .dataset_harmonizer import DatasetHarmonizer
from .dataset_merger import NiNDatasetMerger
from .dataset_statistics import NiNDatasetAnalyzer
from .dataset_validator import NiNDatasetValidator
from .file_utils import save_geodataframe_robust
from .spatial_filter import AOISpatialFilter


@click.group()
@click.version_option(version="0.1.0", prog_name="nin-tools")
def cli():
    """nin-tools: Command line tools for Norwegian Nature Types (NiN) datasets."""
    pass


@cli.command('preprocess-raw-dataset')
@click.argument('config_path', type=click.Path(exists=True, path_type=Path))
@click.option('--override-output-dir', type=click.Path(path_type=Path),
              help="Override output directory from config (default: from config file)")
@click.option('--validate-only', is_flag=True,
              help="Only validate config without processing data (default: False)")
@click.option('--verbose', '-v', is_flag=True, help="Enable verbose output (default: False)")
def preprocess_raw_dataset(
    config_path: Path,
    override_output_dir: Path | None,
    validate_only: bool,
    verbose: bool
):
    """
    Preprocess a raw NiN dataset with specified configuration.

    CONFIG_PATH: Path to the dataset configuration YAML file (contains raw dataset path and output settings)
    """
    # Load and validate configuration
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        click.echo(f"Error loading config file: {e}", err=True)
        raise click.Abort()

    # Get paths from config
    geopackage_path = Path(config['raw_dataset_path'])
    processed_save_path = Path(config['processed_save_path'])

    # Handle output directory override
    if override_output_dir:
        processed_save_path = override_output_dir / processed_save_path.name

    if verbose:
        click.echo(f"Raw dataset: {geopackage_path}")
        click.echo(f"Using config: {config_path}")
        click.echo(f"Output path: {processed_save_path}")

    # Validate configuration against merged schema
    validator = ConfigValidator()
    try:
        validation_result = validator.validate_config(config)
        if not validation_result.is_valid:
            click.echo("Configuration validation failed:", err=True)
            for error in validation_result.errors:
                click.echo(f"  - {error}", err=True)
            raise click.Abort()

        if verbose:
            click.echo("✓ Configuration validation passed")

    except Exception as e:
        click.echo(f"Error during validation: {e}", err=True)
        raise click.Abort()

    if validate_only:
        click.echo("Configuration is valid!")
        return

    # Process the dataset using DatasetHarmonizer
    try:
        # Load the raw dataset
        if verbose:
            click.echo("Loading raw dataset...")
        gdf = gpd.read_file(geopackage_path)

        if verbose:
            click.echo(f"Loaded {len(gdf)} features")

        # Initialize harmonizer and process with config
        harmonizer = DatasetHarmonizer()
        result_gdf = harmonizer.harmonize_dataset_from_config(
            gdf=gdf,
            config=config,
            generate_report=True,
            verbose=verbose
        )

        # Save processed dataset using robust file saving
        save_geodataframe_robust(result_gdf, processed_save_path, driver="GPKG")

        if verbose:
            click.echo(f"✓ Processed dataset saved to: {processed_save_path}")
            click.echo(f"  - Total features: {len(result_gdf)}")
            click.echo(f"  - Columns: {list(result_gdf.columns)}")
        else:
            click.echo(f"Dataset processed successfully: {processed_save_path}")

    except Exception as e:
        click.echo(f"Error processing dataset: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('dataset_name', type=str)
@click.option('--output-dir', '-o', type=click.Path(path_type=Path),
              default=Path("configs/datasets"),
              help="Directory to save the config file (default: configs/datasets)")
@click.option('--template', '-t', type=click.Choice(['point', 'polygon']),
              default='polygon', help="Config template type (default: polygon)")
def create_config(dataset_name: str, output_dir: Path, template: str):
    """
    Create a new dataset configuration template.

    DATASET_NAME: Name for the new dataset configuration
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / f"{dataset_name}.yaml"

    if config_path.exists():
        if not click.confirm(f"Config file {config_path} already exists. Overwrite?"):
            click.echo("Aborted.")
            return

    # Create template configuration
    template_config = _create_config_template(dataset_name, template)

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(template_config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    click.echo(f"Created config template: {config_path}")
    click.echo("Please edit the configuration file to match your dataset structure.")


@cli.command()
@click.argument('config_path', type=click.Path(exists=True, path_type=Path))
def validate_config(config_path: Path):
    """
    Validate a dataset configuration file.

    CONFIG_PATH: Path to the dataset configuration YAML file
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        click.echo(f"Error loading config file: {e}", err=True)
        raise click.Abort()

    validator = ConfigValidator()
    try:
        result = validator.validate_config(config)

        if result.is_valid:
            click.echo("✓ Configuration is valid!")
        else:
            click.echo("Configuration validation failed:", err=True)
            for error in result.errors:
                click.echo(f"  - {error}", err=True)
            raise click.Abort()

    except Exception as e:
        click.echo(f"Error during validation: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('dataset_path', type=click.Path(exists=True, path_type=Path))
@click.option('--output-dir', '-o', type=click.Path(path_type=Path),
              help="Directory for output reports (default: data/harmonized_dataset_statistics)")
@click.option('--dataset-name', '-n', type=str,
              help="Name for the dataset (used in report titles, default: from filename)")
@click.option('--report-prefix', '-p', type=str,
              help="Prefix for report filename (default: geopackage filename)")
@click.option('--no-report', is_flag=True,
              help="Skip generating markdown report, only show statistics (default: False)")
@click.option('--verbose', '-v', is_flag=True, help="Enable verbose output (default: False)")
def analyze_dataset(
    dataset_path: Path,
    output_dir: Path | None,
    dataset_name: str | None,
    report_prefix: str | None,
    no_report: bool,
    verbose: bool
):
    """
    Analyze a harmonized NiN dataset and generate statistics report.

    DATASET_PATH: Path to either:
      - A dataset configuration YAML file (will analyze the processed dataset)
      - A geopackage file (direct analysis)
    """
    try:
        # Determine if input is a config file or direct geopackage
        if dataset_path.suffix.lower() in ['.yaml', '.yml']:
            # Config file provided
            if verbose:
                click.echo(f"Loading config: {dataset_path}")

            with open(dataset_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

            # Use processed dataset from config
            geopackage_path = Path(config['processed_save_path'])

            # Use dataset name from config if not provided
            if not dataset_name:
                dataset_name = config.get('dataset_name', geopackage_path.stem)

            if verbose:
                click.echo(f"Analyzing processed dataset: {geopackage_path}")

        else:
            # Direct geopackage file provided
            geopackage_path = dataset_path
            if verbose:
                click.echo(f"Analyzing dataset: {geopackage_path}")

        # Check that the geopackage file exists
        if not geopackage_path.exists():
            click.echo(f"Error: Dataset file not found: {geopackage_path}", err=True)
            if dataset_path.suffix.lower() in ['.yaml', '.yml']:
                click.echo("Hint: Process the dataset first using preprocess-raw-dataset command", err=True)
            raise click.Abort()

        # Initialize analyzer
        analyzer_kwargs = {}
        if output_dir:
            analyzer_kwargs['output_dir'] = output_dir
        if report_prefix:
            analyzer_kwargs['report_save_prefix'] = report_prefix

        analyzer = NiNDatasetAnalyzer(geopackage_path, **analyzer_kwargs)

        if verbose:
            click.echo(f"Loaded dataset with {len(analyzer.gdf)} features")

        # Run analysis
        results = analyzer.analyze_all(
            generate_report=not no_report,
            dataset_name=dataset_name
        )

        # Display key statistics
        global_stats = results['global_stats']
        multi_class_stats = results.get('multi_class_stats', {})
        confidence_stats = results.get('confidence_stats', {})

        click.echo("\n📊 Dataset Statistics:")
        click.echo(f"  Total features: {global_stats['total_polygons']:,}")
        click.echo(f"  Features with valid NiN codes: {global_stats['valid_nin_codes']:,}")
        click.echo(f"  Unique NiN codes: {global_stats['unique_codes']}")

        if multi_class_stats:
            multi_count = multi_class_stats.get('multi_class_count', 0)
            click.echo(f"  Features with multi-class assignments: {multi_count:,}")

        if confidence_stats and confidence_stats.get('available', False):
            avg_coverage = confidence_stats.get('overall', {}).get('mean', 0)
            click.echo(f"  Average coverage: {avg_coverage:.1f}%")

        if 'class_distribution' in results:
            class_dist = results['class_distribution']
            if class_dist.get('top_classes') and len(class_dist['top_classes']) > 0:
                top_class = class_dist['top_classes'][0]
                click.echo(f"  Most common class: {top_class['nin_code']} ({top_class['count']:,} features)")

        if not no_report:
            report_path = analyzer.output_dir / f"{analyzer.report_save_prefix}_analysis_report_{analyzer.timestamp}.md"
            click.echo(f"\n✓ Analysis complete! Report saved to: {report_path}")
        else:
            click.echo("\n✓ Analysis complete!")

        if verbose:
            click.echo("\nDetailed statistics:")
            click.echo(f"  Missing codes: {global_stats.get('missing_codes', 0):,}")
            click.echo(f"  Datasets included: {global_stats.get('datasets', 1)}")
            if 'dataset_names' in global_stats:
                click.echo(f"  Dataset names: {', '.join(global_stats['dataset_names'])}")
            click.echo(f"  CRS: {global_stats.get('crs', 'Unknown')}")

            if multi_class_stats:
                single_count = multi_class_stats.get('single_class_count', 0)
                click.echo(f"  Single-class features: {single_count:,}")

            if confidence_stats and confidence_stats.get('available', False):
                coverage_overall = confidence_stats.get('overall', {})
                click.echo(f"  Coverage range: {coverage_overall.get('min', 0):.1f}% - {coverage_overall.get('max', 0):.1f}%")

    except Exception as e:
        click.echo(f"Error analyzing dataset: {e}", err=True)
        if verbose:
            import traceback
            click.echo(traceback.format_exc(), err=True)
        raise click.Abort()


@cli.command()
@click.argument('config_path', type=click.Path(exists=True, path_type=Path))
@click.argument('aoi_project_key', type=str)
@click.argument('aoi_version', type=str)
@click.option('--within-aoi-path', '-w', type=click.Path(path_type=Path),
              help="Path to save data within AOI (required if --outside-aoi-path not specified)")
@click.option('--outside-aoi-path', '-o', type=click.Path(path_type=Path),
              help="Path to save data outside AOI (required if --within-aoi-path not specified)")
@click.option('--use-raw', is_flag=True,
              help="Use raw dataset instead of processed dataset (default: False)")
@click.option('--predicate', '-p', type=click.Choice(['intersects', 'within', 'contains']),
              default='intersects', help="Spatial predicate for filtering (default: intersects)")
@click.option('--verbose', '-v', is_flag=True, help="Enable verbose output (default: False)")
def filter_by_aoi(
    config_path: Path,
    aoi_project_key: str,
    aoi_version: str,
    within_aoi_path: Path | None,
    outside_aoi_path: Path | None,
    use_raw: bool,
    predicate: str,
    verbose: bool
):
    """
    Filter a NiN dataset by Area of Interest (AOI).

    CONFIG_PATH: Path to the dataset configuration YAML file
    AOI_PROJECT_KEY: AOI project key from configs/datasets/aoi/areas_of_interest.yaml (e.g., 'fjell-project-AOI')
    AOI_VERSION: AOI version from configs/datasets/aoi/areas_of_interest.yaml (e.g., '20250911-lavland')
    """
    # Validate that at least one output path is specified
    if not within_aoi_path and not outside_aoi_path:
        click.echo("Error: At least one of --within-aoi-path or --outside-aoi-path must be specified", err=True)
        raise click.Abort()

    try:
        # Load dataset configuration
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        # Determine dataset path (raw or processed)
        if use_raw:
            dataset_path = Path(config['raw_dataset_path'])
        else:
            # Use processed dataset path
            dataset_path = Path(config['processed_save_path'])

        dataset_name = config['dataset_name']

        if verbose:
            click.echo(f"Dataset: {dataset_name}")
            click.echo(f"AOI: {aoi_project_key} -> {aoi_version}")
            click.echo(f"Using {'raw' if use_raw else 'processed'} dataset")
            click.echo(f"Dataset path: {dataset_path}")
            click.echo(f"Spatial predicate: {predicate}")

        if not dataset_path.exists():
            click.echo(f"Error: Dataset file not found: {dataset_path}", err=True)
            if not use_raw:
                click.echo("Hint: Try using --use-raw flag or process the dataset first", err=True)
            raise click.Abort()

        # Initialize spatial filter
        spatial_filter = AOISpatialFilter()

        # Load dataset
        if verbose:
            click.echo("Loading dataset...")
        nin_data = gpd.read_file(dataset_path)

        if verbose:
            click.echo(f"Loaded {len(nin_data)} features")

        # Create output directories if needed
        if within_aoi_path:
            within_aoi_path.parent.mkdir(parents=True, exist_ok=True)
        if outside_aoi_path:
            outside_aoi_path.parent.mkdir(parents=True, exist_ok=True)

        # Perform filtering
        if verbose:
            click.echo("Performing spatial filtering...")

        within_data, outside_data = spatial_filter.filter_by_aoi(
            nin_data=nin_data,
            aoi_group=aoi_project_key,
            aoi_name=aoi_version,
            within_aoi_path=within_aoi_path,
            outside_aoi_path=outside_aoi_path,
            predicate=predicate
        )

        # Report results
        click.echo("\n📍 Spatial Filtering Results:")

        if within_data is not None:
            click.echo(f"  Features within AOI: {len(within_data):,}")
            if within_aoi_path:
                click.echo(f"  Saved to: {within_aoi_path}")

        if outside_data is not None:
            click.echo(f"  Features outside AOI: {len(outside_data):,}")
            if outside_aoi_path:
                click.echo(f"  Saved to: {outside_aoi_path}")

        total_filtered = 0
        if within_data is not None:
            total_filtered += len(within_data)
        if outside_data is not None:
            total_filtered += len(outside_data)

        click.echo(f"  Total features processed: {total_filtered:,}")

        if verbose:
            if within_data is not None and outside_data is not None:
                within_pct = (len(within_data) / len(nin_data)) * 100
                outside_pct = (len(outside_data) / len(nin_data)) * 100
                click.echo(f"  Within AOI: {within_pct:.1f}%")
                click.echo(f"  Outside AOI: {outside_pct:.1f}%")

        click.echo("\n✓ Spatial filtering complete!")

    except FileNotFoundError as e:
        if "Areas of interest" in str(e):
            click.echo("Error: AOI configuration file not found. Check configs/datasets/aoi/areas_of_interest.yaml", err=True)
        else:
            click.echo(f"Error: File not found: {e}", err=True)
        raise click.Abort()
    except KeyError as e:
        click.echo(f"Error: AOI not found in configuration. Check project_key '{aoi_project_key}' and version '{aoi_version}'", err=True)
        if verbose:
            click.echo(f"KeyError details: {e}", err=True)
        raise click.Abort()
    except Exception as e:
        click.echo(f"Error during spatial filtering: {e}", err=True)
        if verbose:
            import traceback
            click.echo(traceback.format_exc(), err=True)
        raise click.Abort()


@cli.command('create-ml-dataset')
@click.argument('dataset_paths', nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--dataset-names', '-n', multiple=True,
              help="Names for datasets (must match number of paths, default: use filenames)")
@click.option('--output-path', '-o', type=click.Path(path_type=Path), required=True,
              help="Path for ML-ready dataset output (.gpkg for spatial, .csv for non-spatial)")
@click.option('--summary-path', '-s', type=click.Path(path_type=Path),
              help="Path for huvudtyper summary table (.csv)")
@click.option('--encoding', '-e', type=click.Choice(['none', 'one_hot']), default='one_hot',
              help="Encoding method for nin_codes (default: one_hot)")
@click.option('--min-class-count', type=int, default=None,
              help="Minimum observations required for a class to be included in one-hot encoding (default: include all)")
@click.option('--resolve-overlaps', is_flag=True,
              help="Auto-resolve small overlapping geometries during merge (requires UTM/projected CRS)")
@click.option('--overlap-strategy', type=click.Choice(['keep_larger', 'keep_first', 'dataset_priority']), default='dataset_priority',
              help="Strategy for resolving overlaps (default: dataset_priority uses dataset order)")
@click.option('--dissolve-adjacent', is_flag=True,
              help="Dissolve adjacent polygons with same NiN code (reduces complexity)")
@click.option('--no-geometry', is_flag=True,
              help="Exclude geometry from output (saves as CSV instead of GPKG)")
@click.option('--included-nin-types', type=str, default=None,
              help="Comma-separated list of NiN types to include in output (e.g., 'NA-TC01,NA-TB01')")
@click.option('--verbose', '-v', is_flag=True, help="Enable verbose output")
def create_ml_dataset(
    dataset_paths: tuple[Path, ...],
    dataset_names: tuple[str, ...],
    output_path: Path,
    summary_path: Path | None,
    encoding: str,
    min_class_count: int | None,
    resolve_overlaps: bool,
    overlap_strategy: str,
    dissolve_adjacent: bool,
    no_geometry: bool,
    included_nin_types: str | None,
    verbose: bool
):
    """
    Create an ML-ready dataset from one or more harmonized NiN datasets.

    DATASET_PATHS: Paths to harmonized dataset files (.gpkg)

    This command prepares datasets for machine learning by applying encoding
    transformations, resolving overlaps, and optionally combining multiple sources.
    Can be used with a single dataset or multiple datasets.

    Examples:
      # Prepare single dataset with one-hot encoding (default)
      nin-tools create-ml-dataset data/processed/dataset.gpkg -o ml_ready.gpkg

      # Combine multiple datasets into one ML-ready dataset
      nin-tools create-ml-dataset data/processed/*.gpkg -o merged.gpkg

      # With cleanup: resolve overlaps + dissolve adjacent polygons with same class
      nin-tools create-ml-dataset data/processed/*.gpkg -o merged.gpkg --resolve-overlaps --dissolve-adjacent

      # Without one-hot encoding (keep nin_code column as-is)
      nin-tools create-ml-dataset data/processed/*.gpkg -e none -o merged.gpkg

      # With custom dataset names
      nin-tools create-ml-dataset data/processed/*.gpkg -n "ANO" -n "Natur i vern" -o merged.gpkg

      # Filter to include only specific NiN types
      nin-tools create-ml-dataset data/processed/*.gpkg -o merged.gpkg --included-nin-types "NA-TC01,NA-TB01"

      # Include summary table
      nin-tools create-ml-dataset data/processed/*.gpkg -o merged.gpkg -s summary.csv
    """
    try:
        # Convert paths to list
        dataset_paths_list = list(dataset_paths)

        # Validate dataset names if provided
        if dataset_names:
            if len(dataset_names) != len(dataset_paths_list):
                click.echo(f"Error: Number of dataset names ({len(dataset_names)}) must match number of paths ({len(dataset_paths_list)})", err=True)
                raise click.Abort()
            dataset_names_list = list(dataset_names)
        else:
            dataset_names_list = None

        if verbose:
            click.echo(f"Merging {len(dataset_paths_list)} datasets:")
            for i, path in enumerate(dataset_paths_list):
                name = dataset_names_list[i] if dataset_names_list else path.stem
                click.echo(f"  {i+1}. {name}: {path}")

        # Initialize merger
        merger = NiNDatasetMerger()

        # Perform merge
        if verbose:
            click.echo(f"\nMerging datasets with encoding='{encoding}', include_geometry={not no_geometry}...")

        merged_gdf = merger.merge_datasets(
            dataset_paths=[str(p) for p in dataset_paths_list],
            dataset_names=dataset_names_list,
            output_path=output_path,
            encoding=encoding,  # type: ignore
            include_geometry=not no_geometry,
            min_class_count=min_class_count,
            resolve_overlaps=resolve_overlaps,
            overlap_resolution=overlap_strategy,  # type: ignore
            dissolve_adjacent=dissolve_adjacent,
            verbose=verbose
        )

        # Filter by included NiN types if specified
        if included_nin_types:
            if verbose:
                click.echo(f"\nFiltering to include only specified NiN types: {included_nin_types}")

            # Parse comma-separated list
            nin_types_list = [t.strip() for t in included_nin_types.split(',')]

            # Filter the merged dataset
            before_count = len(merged_gdf)

            if 'nin_code' in merged_gdf.columns:
                # Handle both single and multi-class assignments (pipe-separated)
                def matches_included_types(nin_code):
                    """Check if nin_code matches any of the included types."""
                    if pd.isna(nin_code):
                        return False
                    # Handle pipe-separated multi-class codes
                    codes = [c.strip() for c in str(nin_code).split('|')]
                    # Keep if ANY code matches the included types
                    return any(code in nin_types_list for code in codes)

                mask = merged_gdf['nin_code'].apply(matches_included_types)
                merged_gdf = merged_gdf[mask].copy()

                after_count = len(merged_gdf)
                removed_count = before_count - after_count

                click.echo(f"  Filtered from {before_count:,} to {after_count:,} features ({removed_count:,} removed)")

                if after_count == 0:
                    click.echo("  ⚠️  Warning: No features match the specified NiN types!", err=True)
            else:
                click.echo("  ⚠️  Warning: 'nin_code' column not found, skipping NiN type filtering", err=True)

            # Re-save the filtered dataset
            if verbose:
                click.echo(f"  Saving filtered dataset to: {output_path}")

            if no_geometry:
                merged_gdf.to_csv(output_path, index=False)
            else:
                from .file_utils import save_geodataframe_robust
                save_geodataframe_robust(merged_gdf, output_path, driver="GPKG")

        # Generate merge report
        if verbose:
            click.echo("\nGenerating merge report...")

        report_path = merger.generate_merge_report()

        # Report results
        click.echo(f"\n✓ Successfully merged {len(dataset_paths_list)} datasets")
        click.echo(f"  Total features: {len(merged_gdf):,}")
        if included_nin_types:
            click.echo(f"  Filtered to NiN types: {included_nin_types}")
        click.echo(f"  📄 Merge report: {report_path}")
        click.echo(f"  Columns: {len(merged_gdf.columns)}")
        click.echo(f"  Output saved to: {output_path}")

        if encoding == "one_hot":
            # Count one-hot encoded columns
            nin_columns = [col for col in merged_gdf.columns if col.startswith('nin_')]
            click.echo(f"  One-hot encoded columns: {len(nin_columns)}")

        # Create summary table if requested
        if summary_path:
            if verbose:
                click.echo("\nCreating hoofdtyper summary table...")

            summary_df = merger.create_hovedtyper_summary_table_from_gdf(
                merged_gdf=merged_gdf,
                output_path=summary_path,
                verbose=verbose
            )

            click.echo(f"✓ Summary table saved to: {summary_path}")
            click.echo(f"  Huvudtyper covered: {len(summary_df)}")
            click.echo(f"  Total observations: {summary_df['total'].sum():,}")

            # Show top 10 most common hovedtyper
            top_hovedtyper = summary_df.nlargest(10, 'total')
            if len(top_hovedtyper) > 0:
                click.echo("\n📊 Top 10 most common hovedtyper:")
                for _, row in top_hovedtyper.iterrows():
                    click.echo(f"  {row['nin_hovedtype']}: {row['total']:,} observations")

        if verbose:
            # Additional statistics
            if 'source_dataset' in merged_gdf.columns:
                click.echo("\n📈 Dataset contribution:")
                source_counts = merged_gdf['source_dataset'].value_counts()
                for dataset, count in source_counts.items():
                    pct = (count / len(merged_gdf)) * 100
                    click.echo(f"  {dataset}: {count:,} features ({pct:.1f}%)")

            if 'nin_code' in merged_gdf.columns:
                unique_codes = merged_gdf['nin_code'].nunique()
                click.echo(f"\n🔢 Unique NiN codes: {unique_codes}")

    except Exception as e:
        click.echo(f"Error merging datasets: {e}", err=True)
        if verbose:
            import traceback
            click.echo(traceback.format_exc(), err=True)
        raise click.Abort()


@cli.command()
@click.argument('dataset_path', type=click.Path(exists=True, path_type=Path))
@click.option('--fix-geometries/--no-fix-geometries', default=True,
              help="Attempt to fix invalid geometries (default: True)")
@click.option('--output-path', '-o', type=click.Path(path_type=Path),
              help="Path to save fixed dataset (only if geometries were fixed)")
@click.option('--report-dir', type=click.Path(path_type=Path),
              default=None,
              help="Directory for validation reports (default: <repo_root>/data/validation_reports)")
@click.option('--min-overlap-area', type=float, default=0.01,
              help="Minimum overlap area in m² to consider (default: 0.01)")
@click.option('--no-report', is_flag=True,
              help="Skip generating validation report (default: False)")
@click.option('--verbose', '-v', is_flag=True, help="Enable verbose output (default: False)")
def validate_dataset(
    dataset_path: Path,
    fix_geometries: bool,
    output_path: Path | None,
    report_dir: Path | None,
    min_overlap_area: float,
    no_report: bool,
    verbose: bool
):
    """
    Validate a merged NiN dataset.

    DATASET_PATH: Path to merged dataset geopackage file (.gpkg)

    This command validates merged NiN datasets by checking:
    - Geometry validity (with optional automatic fixing)
    - Correct NiN 3.0 codes in one-hot encoded columns
    - No missing observations (rows with all zeros in one-hot encoding)

    Examples:
      # Basic validation
      nin-tools validate-dataset data/merged/dataset.gpkg

      # Validation with geometry fixing and save
      nin-tools validate-dataset data/merged/dataset.gpkg -o data/merged/dataset_fixed.gpkg

      # Validation without geometry fixing
      nin-tools validate-dataset data/merged/dataset.gpkg --no-fix-geometries -v
    """
    try:
        if verbose:
            click.echo(f"Loading dataset: {dataset_path}")

        # Load dataset
        gdf = gpd.read_file(dataset_path)

        if verbose:
            click.echo(f"Loaded {len(gdf)} features with {len(gdf.columns)} columns")

        # Initialize validator
        validator = NiNDatasetValidator()

        # Perform validation
        if verbose:
            click.echo("\nRunning validation...")

        result = validator.validate_dataset(
            gdf=gdf,
            fix_geometries=fix_geometries,
            min_overlap_area=min_overlap_area,
            verbose=verbose
        )

        # Display results
        click.echo("\n" + "="*60)
        if result.is_valid:
            click.echo("✓ VALIDATION PASSED")
        else:
            click.echo("✗ VALIDATION FAILED")
        click.echo("="*60)

        # Display errors
        if result.errors:
            click.echo("\n❌ Errors:")
            for error in result.errors:
                click.echo(f"  • {error}")

        # Display warnings
        if result.warnings:
            click.echo("\n⚠️  Warnings:")
            for warning in result.warnings:
                click.echo(f"  • {warning}")

        # Geometry validation details
        if result.geometry_validation:
            geom_val = result.geometry_validation
            click.echo("\n📐 Geometry Validation:")
            click.echo(f"  Total geometries: {geom_val['total_count']:,}")
            click.echo(f"  Invalid geometries: {geom_val['invalid_count']:,}")
            if geom_val.get('fixed_count', 0) > 0:
                click.echo(f"  Fixed geometries: {geom_val['fixed_count']:,}")

        # Code validation details
        if result.code_validation:
            code_val = result.code_validation
            click.echo("\n🏷️  NiN Code Validation:")
            click.echo(f"  Total one-hot columns: {code_val['total_columns']:,}")
            click.echo(f"  Valid codes: {code_val['valid_count']:,}")
            click.echo(f"  Invalid codes: {code_val['invalid_count']:,}")

            if code_val['invalid_codes'] and verbose:
                click.echo("\n  Invalid code details:")
                for item in code_val['invalid_codes'][:10]:  # Show first 10
                    click.echo(f"    • Column: {item['column']} - {item.get('reason', 'Invalid')}")
                if len(code_val['invalid_codes']) > 10:
                    remaining = len(code_val['invalid_codes']) - 10
                    click.echo(f"    ... and {remaining} more")

        # Observation validation details
        if result.observation_validation:
            obs_val = result.observation_validation
            click.echo("\n🔍 Observation Validation:")
            click.echo(f"  Total rows: {obs_val['total_rows']:,}")
            click.echo(f"  Rows with missing observations: {obs_val['missing_observation_count']:,}")
            if obs_val['missing_observation_count'] > 0:
                click.echo(f"  Missing observation percentage: {obs_val['missing_observation_percentage']:.2f}%")

                if verbose and obs_val['missing_observation_indices']:
                    click.echo("\n  Sample indices with missing observations:")
                    sample_indices = obs_val['missing_observation_indices'][:10]
                    click.echo(f"    {sample_indices}")

        # Overlap validation details
        if result.overlap_validation:
            overlap_val = result.overlap_validation
            click.echo("\n🔄 Overlap Validation:")
            click.echo(f"  Total geometries checked: {overlap_val['total_count']:,}")
            click.echo(f"  Has overlaps: {'Yes' if overlap_val['has_overlaps'] else 'No'}")
            if overlap_val['has_overlaps']:
                click.echo(f"  Overlapping geometry pairs: {overlap_val['overlap_count']:,}")
                if overlap_val.get('filtered_out_count', 0) > 0:
                    click.echo(f"  Filtered out (< {overlap_val.get('min_overlap_area', 0.01)} m²): {overlap_val['filtered_out_count']:,}")
                click.echo(f"  Total overlap area: {overlap_val['total_overlap_area']:,.2f} m²")
                click.echo(f"  Overlap area percentage: {overlap_val['overlap_area_percentage']:.2f}%")
                click.echo(f"  Same NiN code overlaps: {overlap_val['same_code_overlaps']:,}")
                click.echo(f"  Different NiN code overlaps: {overlap_val['different_code_overlaps']:,}")

                # Show dataset overlap matrix
                if overlap_val['dataset_overlap_matrix']:
                    click.echo("\n  📊 Overlaps by dataset pairs:")
                    for entry in overlap_val['dataset_overlap_matrix'][:10]:
                        ds1, ds2 = entry['datasets']
                        click.echo(f"    {ds1} ↔ {ds2}: {entry['count']:,} pairs ({entry['total_area']:,.2f} m²)")
                    if len(overlap_val['dataset_overlap_matrix']) > 10:
                        remaining = len(overlap_val['dataset_overlap_matrix']) - 10
                        click.echo(f"    ... and {remaining} more dataset pairs")

                # Show NiN code conflicts
                if overlap_val['nin_code_conflicts']:
                    click.echo("\n  ⚠️  Top NiN code conflicts:")
                    for conflict in overlap_val['nin_code_conflicts'][:10]:
                        code1, code2 = conflict['codes']
                        click.echo(f"    {code1} vs {code2}: {conflict['count']:,} overlaps ({conflict['total_area']:,.2f} m²)")
                    if len(overlap_val['nin_code_conflicts']) > 10:
                        remaining = len(overlap_val['nin_code_conflicts']) - 10
                        click.echo(f"    ... and {remaining} more conflicts")

                if verbose and overlap_val['overlapping_pairs']:
                    click.echo("\n  Sample overlapping pairs (showing first 10):")
                    for pair in overlap_val['overlapping_pairs'][:10]:
                        codes_info = ""
                        if pair.get('left_nin_code') and pair.get('right_nin_code'):
                            match_str = "✓" if pair['codes_match'] else "✗"
                            codes_info = f" [{match_str} {pair['left_nin_code']} vs {pair['right_nin_code']}]"
                        click.echo(f"    Geometry {pair['index_left']} ↔ {pair['index_right']}: {pair['overlap_area']:,.2f} m²{codes_info}")
                    if len(overlap_val['overlapping_pairs']) > 10:
                        remaining = len(overlap_val['overlapping_pairs']) - 10
                        click.echo(f"    ... and {remaining} more pairs")

        # Save fixed dataset if requested
        if result.fixed_gdf is not None and output_path:
            if verbose:
                click.echo(f"\nSaving fixed dataset to: {output_path}")

            save_geodataframe_robust(result.fixed_gdf, output_path, driver="GPKG")
            click.echo(f"✓ Fixed dataset saved to: {output_path}")
        elif result.fixed_gdf is not None and not output_path:
            click.echo("\n💡 Tip: Use --output-path to save the fixed dataset")

        # Generate validation report
        if not no_report:
            if verbose:
                click.echo("\nGenerating validation report...")

            dataset_name = dataset_path.stem
            report_path = validator.generate_validation_report(
                result=result,
                dataset_name=dataset_name,
                output_dir=report_dir
            )
            click.echo(f"\n📄 Validation report saved to: {report_path}")

        # Exit with appropriate code
        if not result.is_valid:
            raise click.Abort()

    except Exception as e:
        click.echo(f"\n❌ Error during validation: {e}", err=True)
        if verbose:
            import traceback
            click.echo(traceback.format_exc(), err=True)
        raise click.Abort()


def _create_config_template(dataset_name: str, spatial_type: str) -> dict[str, Any]:
    """Create a configuration template based on spatial type."""

    # Create ordered config to match existing file structure
    base_config = {}

    # Basic dataset info
    base_config['dataset_name'] = dataset_name
    base_config['description'] = f"{dataset_name} dataset description"
    base_config['spatial_type'] = spatial_type
    base_config['nin_version'] = "NiN3.0"

    # Dataset paths and output settings (EDIT THESE)
    base_config['raw_dataset_path'] = "/path/to/your/raw/dataset.gpkg"
    base_config['processed_save_path'] = f"data/processed/{dataset_name}_harmonized_20250928.gpkg"

    # Initialize column mappings with geometry
    base_config['column_mappings'] = {'geometry': 'geometry'}

    if spatial_type == 'point':
        base_config['column_mappings'].update({
            'point_id_column': 'polygon_id',  # Comment: Replace with actual column name
            'nin_code_column': 'nin_code',    # Comment: Replace with actual column name
            'coverage_column': 'nin_coverage', # Comment: Replace with actual column name for fractional cover
            # 'uncertainty_column': 'nin_uncertainty', # Uncomment if dataset has uncertainty data
        })
        base_config['quality_filters'] = [
            {
                'name': 'remove_no_nin_code',
                'description': 'Remove entries without NiN classification',
                'condition': 'nin_code_column.notna()'  # Update column name
            },
            {
                'name': 'coverage_threshold',
                'description': 'Keep only entries with >= 50% coverage',
                'condition': 'coverage_column >= 50'  # Update column name
            }
        ]
    else:  # polygon
        base_config['column_mappings'].update({
            'polygon_id_column': 'polygon_id',  # Comment: Replace with actual column name
            'nin_code_column': 'nin_code',      # Comment: Replace with actual column name
            'coverage_column': 'nin_coverage',  # Comment: Replace with actual column name for fractional cover
            # 'uncertainty_column': 'nin_uncertainty', # Uncomment if dataset has uncertainty data
        })
        base_config['quality_filters'] = [
            {
                'name': 'remove_no_nin_code',
                'description': 'Remove entries without NiN classification',
                'condition': 'nin_code_column.notna()'  # Update column name
            },
            {
                'name': 'coverage_threshold',
                'description': 'Keep only entries with >= 50% coverage',
                'condition': 'coverage_column >= 50'  # Update column name
            }
        ]

    # Add quality_filters and preprocessing last to match existing structure
    # (quality_filters already set above based on spatial_type)
    base_config['preprocessing'] = {
        'fix_geometries': False,  # Set to True to fix invalid geometries using make_valid()
        'validate_nin_codes': False  # Set to True to validate and fix NiN codes (adds NA- prefix if missing)
    }

    return base_config


if __name__ == '__main__':
    cli()