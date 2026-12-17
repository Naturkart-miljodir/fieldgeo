#!/usr/bin/env python3
"""
Create correct NiN 2.3 mapping unit conversion files using the proper hierarchical relationships.
"""

import json
from collections import defaultdict
from pathlib import Path


def create_correct_mapping_files():
    """Create mapping files using the correct Grunntyper relationships from the API."""

    root_path = Path(__file__).parents[2]
    # Load the data
    with open(root_path / 'configs' / 'nin_2_3_all_codes.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Find all kartleggingsenheter
    kartleggingsenheter = [item for item in data if item.get('Kategori') == 'Kartleggingsenhet']

    # Create output directory
    output_dir = Path('configs/nin_mapping_unit_conversion')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Creating Correct NiN 2.3 Mapping Unit Conversions ===\n")

    # Group by mapping pattern (C, D, E, etc.)
    by_pattern = defaultdict(list)
    for item in kartleggingsenheter:
        code_id = item.get('Kode', {}).get('Id', '')
        if code_id.startswith('NA '):
            # Find the pattern (C, D, E, etc.)
            for pattern in ['B', 'C', 'D', 'E']:
                if f'-{pattern}-' in code_id:
                    by_pattern[pattern].append(item)
                    break

    print(f"Found mapping patterns: {sorted(by_pattern.keys())}")

    # Create mappings for each pattern
    all_mappings = {}

    for pattern in sorted(by_pattern.keys()):
        print(f"\nProcessing pattern: {pattern}")
        pattern_items = by_pattern[pattern]

        # Create mappings using the Grunntyper field
        pattern_mappings_full = {}
        pattern_mappings_simple = {}

        for item in pattern_items:
            code_id = item.get('Kode', {}).get('Id', '')
            grunntyper_list = item.get('Grunntyper', [])

            if code_id and grunntyper_list:
                # Remove NA prefix from kartleggingsenhet code
                clean_code = code_id.replace('NA ', '')

                # Extract grunntype codes and remove NA prefix
                grunntype_codes = []
                for grunntype in grunntyper_list:
                    if isinstance(grunntype, dict):
                        gt_code = grunntype.get('Kode', {}).get('Id', '')
                        if gt_code:
                            clean_gt_code = gt_code.replace('NA ', '')
                            grunntype_codes.append(clean_gt_code)

                if grunntype_codes:
                    # Sort for consistent ordering
                    grunntype_codes.sort()
                    pattern_mappings_full[clean_code] = grunntype_codes
                    # Simple mapping uses first grunntype
                    pattern_mappings_simple[clean_code] = grunntype_codes[0]

        print(f"  Created {len(pattern_mappings_full)} mappings")

        # Save pattern-specific mapping files
        if pattern_mappings_full:
            # Full mapping (all grunntyper)
            full_filename = output_dir / f'nin_2_3_{pattern.lower()}_code_to_grunntype_full.json'
            with open(full_filename, 'w', encoding='utf-8') as f:
                json.dump(pattern_mappings_full, f, indent=2, ensure_ascii=False)

            # Simple mapping (first grunntype only)
            simple_filename = output_dir / f'nin_2_3_{pattern.lower()}_code_to_grunntype_simple.json'
            with open(simple_filename, 'w', encoding='utf-8') as f:
                json.dump(pattern_mappings_simple, f, indent=2, ensure_ascii=False)

            print(f"  Saved: {full_filename.name} and {simple_filename.name}")

            # Store for summary
            all_mappings[pattern] = {
                'full': pattern_mappings_full,
                'simple': pattern_mappings_simple,
                'count': len(pattern_mappings_full)
            }

            # Show examples
            print(f"  Examples:")
            for code, grunntyper in list(pattern_mappings_full.items())[:3]:
                if len(grunntyper) == 1:
                    print(f"    {code} -> {grunntyper[0]}")
                else:
                    print(f"    {code} -> {', '.join(grunntyper)}")

    # Create a comprehensive summary file
    summary = {
        'description': 'NiN 2.3 mapping unit conversion summary (using correct hierarchical relationships)',
        'patterns': {},
        'total_mappings': sum(mapping['count'] for mapping in all_mappings.values())
    }

    for pattern, mapping_data in all_mappings.items():
        summary['patterns'][pattern] = {
            'description': f'Mapping unit pattern {pattern} to grunntyper (using API Grunntyper field)',
            'mapping_count': mapping_data['count'],
            'files': {
                'full': f'nin_2_3_{pattern.lower()}_code_to_grunntype_full.json',
                'simple': f'nin_2_3_{pattern.lower()}_code_to_grunntype_simple.json'
            }
        }

    summary_filename = output_dir / 'mapping_conversion_summary.json'
    with open(summary_filename, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== Summary ===")
    print(f"Total patterns processed: {len(all_mappings)}")
    print(f"Total mappings created: {summary['total_mappings']}")
    print(f"Summary saved to: {summary_filename}")

    # Test the specific examples mentioned
    if 'C' in all_mappings:
        c_mappings = all_mappings['C']['full']
        if 'T4-C-16' in c_mappings:
            print(f"\nTest case T4-C-16: {c_mappings['T4-C-16']}")

    if 'D' in all_mappings:
        d_mappings = all_mappings['D']['full']
        if 'T4-D-6' in d_mappings:
            print(f"Test case T4-D-6: {d_mappings['T4-D-6']}")

if __name__ == '__main__':
    create_correct_mapping_files()