"""
Dataset statistics and analysis module for NiN datasets.

This module provides comprehensive analysis capabilities for harmonized NiN datasets,
including multi-class assignment analysis, class distribution statistics, coverage
analysis, and markdown report generation.
"""

import warnings
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .nin_conversions import get_long_name_from_nin_code

warnings.filterwarnings('ignore', category=UserWarning)

ROOT_PATH: Path = Path(__file__).parents[1]

class NiNDatasetAnalyzer:
    """
    Comprehensive analyzer for harmonized NiN datasets.

    This class provides methods to analyze NiN datasets and generate detailed
    statistics and reports including multi-class assignment analysis, nature
    type distributions, and data quality metrics.
    """

    def __init__(self, gpkg_path: str | Path, output_dir: str | Path = ROOT_PATH / "data/harmonized_dataset_statistics", report_save_prefix: str | None = None):
        """
        Initialize the analyzer with a geopackage file.

        Args:
            gpkg_path: Path to the geopackage file
            output_dir: Directory for output files (reports)
            report_save_prefix: Optional prefix for report filename. If not provided, uses the geopackage file stem.
        """
        self.gpkg_path = Path(gpkg_path)
        self.gdf = gpd.read_file(self.gpkg_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.report_save_prefix = report_save_prefix or self.gpkg_path.stem
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    def analyze_all(self, generate_report: bool = True, dataset_name: str | None = None) -> dict:
        """
        Run complete analysis and optionally generate report.

        Args:
            generate_report: Whether to generate markdown report
            dataset_name: Name for the dataset (used in report titles)

        Returns:
            Dictionary containing all analysis results
        """
        print(f"Analyzing NiN dataset with {len(self.gdf)} rows...")

        # Generate all analyses
        results = {
            'global_stats': self.analyze_global_statistics(),
            'multi_class_stats': self.analyze_multi_class(),
            'class_distribution': self.analyze_class_distribution(),
            'coverage_stats': self.analyze_coverage(),
            'dataset_breakdown': self.analyze_by_dataset(),
            'timestamp': self.timestamp
        }

        # Generate markdown report if requested
        if generate_report:
            report_path = self.generate_markdown_report(results, dataset_name)
            results['report_path'] = str(report_path)
            print(f"📊 Report saved to: {results['report_path']}")

        print("✅ Analysis complete!")
        return results

    def analyze_global_statistics(self) -> dict:
        """Analyze global dataset statistics."""
        valid_codes = self.gdf[self.gdf['nin_code'].notna()]

        return {
            'total_polygons': len(self.gdf),
            'valid_nin_codes': len(valid_codes),
            'missing_codes': len(self.gdf) - len(valid_codes),
            'unique_codes': valid_codes['nin_code'].nunique(),
            'datasets': self.gdf['dataset_id'].nunique() if 'dataset_id' in self.gdf.columns else 1,
            'dataset_names': list(self.gdf['dataset_id'].unique()) if 'dataset_id' in self.gdf.columns else ['unknown'],
            'crs': str(self.gdf.crs),
            'spatial_extent': {
                'minx': self.gdf.total_bounds[0],
                'miny': self.gdf.total_bounds[1],
                'maxx': self.gdf.total_bounds[2],
                'maxy': self.gdf.total_bounds[3]
            }
        }

    def analyze_multi_class(self) -> dict:
        """Analyze multi-class assignments."""
        valid_codes = self.gdf[self.gdf['nin_code'].notna()]
        single_class = valid_codes[~valid_codes['nin_code'].str.contains('\\|', na=False)]
        multi_class = valid_codes[valid_codes['nin_code'].str.contains('\\|', na=False)]

        # Multi-class breakdown
        multi_breakdown = []
        if len(multi_class) > 0:
            unique_multi = multi_class['nin_code'].value_counts()
            for code, count in unique_multi.items():
                classes = code.split('|')
                percentage = (count / len(valid_codes)) * 100
                multi_breakdown.append({
                    'combination': code,
                    'count': count,
                    'percentage': percentage,
                    'num_classes': len(classes),
                    'classes': classes
                })

        # Complexity analysis
        complexity_stats = {}
        for item in multi_breakdown:
            num_classes = item['num_classes']
            if num_classes not in complexity_stats:
                complexity_stats[num_classes] = {'combinations': 0, 'polygons': 0}
            complexity_stats[num_classes]['combinations'] += 1
            complexity_stats[num_classes]['polygons'] += item['count']

        return {
            'total_valid': len(valid_codes),
            'single_class_count': len(single_class),
            'multi_class_count': len(multi_class),
            'single_class_percentage': len(single_class) / len(valid_codes) * 100 if len(valid_codes) > 0 else 0,
            'multi_class_percentage': len(multi_class) / len(valid_codes) * 100 if len(valid_codes) > 0 else 0,
            'unique_combinations': len(multi_breakdown),
            'breakdown': multi_breakdown,
            'complexity_stats': complexity_stats
        }

    def analyze_class_distribution(self) -> dict:
        """Analyze distribution of nature type classes."""
        valid_codes = self.gdf[self.gdf['nin_code'].notna()]

        # Overall distribution
        class_counts = valid_codes['nin_code'].value_counts()

        # Separate single and multi-class
        single_class = valid_codes[~valid_codes['nin_code'].str.contains('\\|', na=False)]
        multi_class = valid_codes[valid_codes['nin_code'].str.contains('\\|', na=False)]

        single_counts = single_class['nin_code'].value_counts() if len(single_class) > 0 else pd.Series()
        multi_counts = multi_class['nin_code'].value_counts() if len(multi_class) > 0 else pd.Series()

        return {
            'overall_distribution': class_counts,
            'single_class_distribution': single_counts,
            'multi_class_distribution': multi_counts,
            'top_10_overall': class_counts.head(10),
            'top_10_single': single_counts.head(10),
            'rarest_classes': class_counts.tail(10)
        }

    def analyze_coverage(self) -> dict:
        """Analyze coverage scores."""
        # Support both old and new field names for backward compatibility
        coverage_col = None
        if 'nin_coverage' in self.gdf.columns:
            coverage_col = 'nin_coverage'
        elif 'nin_confidence' in self.gdf.columns:
            coverage_col = 'nin_confidence'

        if coverage_col is None:
            return {'available': False}

        valid_codes = self.gdf[self.gdf['nin_code'].notna()]
        single_class = valid_codes[~valid_codes['nin_code'].str.contains('\\|', na=False)]
        multi_class = valid_codes[valid_codes['nin_code'].str.contains('\\|', na=False)]

        coverage_stats = {}

        # Overall coverage
        coverage_stats['overall'] = valid_codes[coverage_col].describe()

        # Single vs multi-class coverage
        if len(single_class) > 0:
            coverage_stats['single_class'] = single_class[coverage_col].describe()
        if len(multi_class) > 0:
            coverage_stats['multi_class'] = multi_class[coverage_col].describe()

        # Determine bins based on value range
        max_val = valid_codes[coverage_col].max()
        min_val = valid_codes[coverage_col].min()

        if max_val <= 10:
            # 0-10 scale (likely fractional coverage)
            bins = [0, 2, 4, 6, 8, 10]
        else:
            # 0-100 scale (percentage coverage)
            bins = [0, 50, 70, 80, 90, 95, 100]

        coverage_stats['distribution'] = pd.cut(
            valid_codes[coverage_col],
            bins=bins,
            include_lowest=True
        ).value_counts().sort_index()
        coverage_stats['value_range'] = (min_val, max_val)

        return {
            'available': True,
            'stats': coverage_stats
        }

    def _get_coverage_mean(self, dataset_data: gpd.GeoDataFrame) -> float | None:
        """Get mean coverage value with backward compatibility."""
        if 'nin_coverage' in dataset_data.columns:
            return dataset_data['nin_coverage'].mean()
        elif 'nin_confidence' in dataset_data.columns:
            return dataset_data['nin_confidence'].mean()
        return None

    def analyze_by_dataset(self) -> dict:
        """Analyze statistics broken down by individual datasets."""
        if 'dataset_id' not in self.gdf.columns:
            return {'available': False}

        dataset_stats = {}

        for dataset_id in self.gdf['dataset_id'].unique():
            dataset_data = self.gdf[self.gdf['dataset_id'] == dataset_id]
            valid_codes = dataset_data[dataset_data['nin_code'].notna()]

            if len(valid_codes) == 0:
                continue

            single_class = valid_codes[~valid_codes['nin_code'].str.contains('\\|', na=False)]
            multi_class = valid_codes[valid_codes['nin_code'].str.contains('\\|', na=False)]

            dataset_stats[dataset_id] = {
                'total_polygons': len(dataset_data),
                'valid_codes': len(valid_codes),
                'single_class': len(single_class),
                'multi_class': len(multi_class),
                'multi_class_percentage': len(multi_class) / len(valid_codes) * 100 if len(valid_codes) > 0 else 0,
                'unique_codes': valid_codes['nin_code'].nunique(),
                'top_classes': valid_codes['nin_code'].value_counts().head(5),
                'coverage_mean': self._get_coverage_mean(dataset_data)
            }

        return {
            'available': True,
            'stats': dataset_stats
        }

    def generate_markdown_report(self, results: dict, dataset_name: str | None = None) -> Path:
        """Generate comprehensive markdown report."""
        global_stats = results['global_stats']
        multi_class_stats = results['multi_class_stats']
        class_dist = results['class_distribution']
        coverage_stats = results['coverage_stats']
        dataset_breakdown = results['dataset_breakdown']

        dataset_title = dataset_name or "NiN Dataset"
        report_path = self.output_dir / f"{self.report_save_prefix}_statistics_{self.timestamp}.md"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"""# {dataset_title} Analysis Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Dataset:** {dataset_title}
**Analyzer:** NiN Dataset Statistics Tool

---

## Executive Summary

This report provides comprehensive statistics for the harmonized NiN (Norwegian Nature Types) dataset, including multi-class assignment analysis, nature type distributions, and data quality metrics.

### Key Findings

- **Total Polygons:** {global_stats['total_polygons']:,}
- **Valid Classifications:** {global_stats['valid_nin_codes']:,} ({global_stats['valid_nin_codes']/global_stats['total_polygons']*100:.1f}%)
- **Multi-Class Rate:** {multi_class_stats['multi_class_percentage']:.1f}% ({multi_class_stats['multi_class_count']:,} polygons)
- **Unique Nature Types:** {global_stats['unique_codes']}

---

## Global Dataset Statistics

### Basic Information
- **Coordinate System:** {global_stats['crs']}
- **Spatial Extent:** {global_stats['spatial_extent']['minx']:.0f}, {global_stats['spatial_extent']['miny']:.0f} to {global_stats['spatial_extent']['maxx']:.0f}, {global_stats['spatial_extent']['maxy']:.0f}
- **Number of Datasets:** {global_stats['datasets']}
- **Dataset Sources:** {', '.join(global_stats['dataset_names'])}

### Classification Statistics
- **Total Polygons:** {global_stats['total_polygons']:,}
- **Valid NiN Codes:** {global_stats['valid_nin_codes']:,}
- **Missing Classifications:** {global_stats['missing_codes']:,} ({global_stats['missing_codes']/global_stats['total_polygons']*100:.1f}%)
- **Unique Nature Types:** {global_stats['unique_codes']}

---

## Multi-Class Assignment Analysis

### Overview
- **Single-Class Assignments:** {multi_class_stats['single_class_count']:,} ({multi_class_stats['single_class_percentage']:.1f}%)
- **Multi-Class Assignments:** {multi_class_stats['multi_class_count']:,} ({multi_class_stats['multi_class_percentage']:.1f}%)
- **Unique Multi-Class Combinations:** {multi_class_stats['unique_combinations']}

### Multi-Class Breakdown
""")

            if multi_class_stats['breakdown']:
                f.write("\n| Rank | Nature Type Combination | Count | % of Total | Number of Classes |\n")
                f.write("|------|------------------------|-------|------------|-------------------|\n")

                for i, item in enumerate(multi_class_stats['breakdown'], 1):
                    # Escape pipes in the combination to prevent table formatting issues
                    combination = item['combination'].replace('|', '\\|')
                    f.write(f"| {i} | {combination} | {item['count']:,} | {item['percentage']:.2f}% | {item['num_classes']} |\n")
            else:
                f.write("\n*No multi-class assignments found in this dataset.*\n")

            # Complexity Analysis
            f.write("\n### Complexity Analysis\n")
            if multi_class_stats['complexity_stats']:
                for num_classes, stats in sorted(multi_class_stats['complexity_stats'].items()):
                    f.write(f"- **{num_classes}-class assignments:** {stats['combinations']} combinations, {stats['polygons']:,} polygons\n")
            else:
                f.write("*All assignments are single-class.*\n")

            # Nature Type Distribution - Complete Inventory
            f.write("\n---\n\n## Nature Type Distribution\n\n")
            f.write(f"All {global_stats['unique_codes']} unique nature types found in the dataset:\n\n")
            f.write("\n| Rank | Nature Type | Name | Count | Percentage | Type |\n")
            f.write("|------|-------------|------|-------|------------|------|\n")

            for i, (code, count) in enumerate(class_dist['overall_distribution'].items(), 1):
                percentage = count / global_stats['valid_nin_codes'] * 100
                class_type = "Multi-Class" if '|' in code else "Single-Class"

                # Get name for the code
                nin_name = ""
                if '|' in code:
                    # Multi-class: get names for all codes
                    codes = [c.strip() for c in code.split('|')]
                    names = []
                    for c in codes:
                        name_info = get_long_name_from_nin_code(c)
                        if name_info:
                            names.append(name_info[0])
                    nin_name = ' \\| '.join(names) if names else ""
                else:
                    # Single code
                    name_info = get_long_name_from_nin_code(code)
                    nin_name = name_info[0] if name_info else ""

                f.write(f"| {i} | `{code}` | {nin_name} | {count:,} | {percentage:.1f}% | {class_type} |\n")

            # Coverage Analysis
            if coverage_stats['available']:
                f.write("\n---\n\n## Coverage Analysis\n\n")

                overall_stats = coverage_stats['stats']['overall']
                f.write("### Overall Coverage Statistics\n")
                f.write(f"- **Mean:** {overall_stats['mean']:.1f}\n")
                f.write(f"- **Median:** {overall_stats['50%']:.1f}\n")
                f.write(f"- **Standard Deviation:** {overall_stats['std']:.1f}\n")
                f.write(f"- **Range:** {overall_stats['min']:.1f} - {overall_stats['max']:.1f}\n")

                if 'single_class' in coverage_stats['stats'] and 'multi_class' in coverage_stats['stats']:
                    single_mean = coverage_stats['stats']['single_class']['mean']
                    multi_mean = coverage_stats['stats']['multi_class']['mean']
                    f.write("\n### Single vs Multi-Class Coverage\n")
                    f.write(f"- **Single-Class Average:** {single_mean:.1f}\n")
                    f.write(f"- **Multi-Class Average:** {multi_mean:.1f}\n")
                    f.write(f"- **Difference:** {multi_mean - single_mean:.1f} points\n")

                # Coverage distribution
                f.write("\n### Coverage Distribution\n")
                f.write("\n| Coverage Range | Count | Percentage |\n")
                f.write("|------------------|-------|------------|\n")

                for interval, count in coverage_stats['stats']['distribution'].items():
                    percentage = count / global_stats['valid_nin_codes'] * 100
                    f.write(f"| {interval} | {count:,} | {percentage:.1f}% |\n")

            # Dataset Breakdown
            if dataset_breakdown['available']:
                f.write("\n---\n\n## Analysis by Dataset\n\n")

                for dataset_id, stats in dataset_breakdown['stats'].items():
                    f.write(f"### Dataset: {dataset_id}\n")
                    f.write(f"- **Total Polygons:** {stats['total_polygons']:,}\n")
                    f.write(f"- **Valid Classifications:** {stats['valid_codes']:,}\n")
                    f.write(f"- **Single-Class:** {stats['single_class']:,} ({100-stats['multi_class_percentage']:.1f}%)\n")
                    f.write(f"- **Multi-Class:** {stats['multi_class']:,} ({stats['multi_class_percentage']:.1f}%)\n")
                    f.write(f"- **Unique Types:** {stats['unique_codes']}\n")

                    if stats['coverage_mean'] is not None:
                        f.write(f"- **Average Coverage:** {stats['coverage_mean']:.1f}\n")

                    f.write("\n")

            # Technical Details
            f.write("\n---\n\n## Technical Details\n\n")
            f.write("- **Analysis Tool:** NiN Dataset Statistics Generator\n")
            f.write(f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"- **Output Directory:** `{self.output_dir}`\n")

        return report_path


def analyze_dataset_from_file(gpkg_path: str | Path,
                             output_dir: str = "data/processed",
                             generate_report: bool = True,
                             dataset_name: str | None = None,
                             report_save_prefix: str | None = None) -> dict:
    """
    Convenience function to analyze a dataset directly from a geopackage file.

    Args:
        gpkg_path: Path to the geopackage file
        output_dir: Directory for output files
        generate_report: Whether to generate markdown report
        dataset_name: Name for the dataset (used in report titles)
        report_save_prefix: Optional prefix for report filename. If not provided, uses the geopackage file stem.

    Returns:
        Dictionary containing all analysis results

    Example:
        >>> results = analyze_dataset_from_file(
        ...     "data/processed/harmonized_ano_final.gpkg",
        ...     dataset_name="ANO Dataset"
        ... )
    """
    print(f"Loading dataset from: {gpkg_path}")

    analyzer = NiNDatasetAnalyzer(gpkg_path, output_dir, report_save_prefix)
    return analyzer.analyze_all(
        generate_report=generate_report,
        dataset_name=dataset_name or Path(gpkg_path).stem
    )


def quick_stats(gpkg_path: str | Path) -> dict:
    """
    Generate quick statistics without full analysis or file outputs.

    Args:
        gpkg_path: Path to the geopackage file

    Returns:
        Dictionary with basic statistics

    Example:
        >>> from nin_tools.dataset_statistics import quick_stats
        >>> stats = quick_stats("dataset.gpkg")
        >>> print(f"Multi-class rate: {stats['multi_class_percentage']:.1f}%")
    """
    analyzer = NiNDatasetAnalyzer(gpkg_path)

    global_stats = analyzer.analyze_global_statistics()
    multi_class_stats = analyzer.analyze_multi_class()

    return {
        'total_polygons': global_stats['total_polygons'],
        'valid_nin_codes': global_stats['valid_nin_codes'],
        'unique_codes': global_stats['unique_codes'],
        'multi_class_percentage': multi_class_stats['multi_class_percentage'],
        'single_class_count': multi_class_stats['single_class_count'],
        'multi_class_count': multi_class_stats['multi_class_count']
    }