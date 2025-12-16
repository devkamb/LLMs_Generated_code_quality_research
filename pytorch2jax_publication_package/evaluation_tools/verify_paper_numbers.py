#!/usr/bin/env python3
"""
Verify all numbers in the research paper against actual data files.
This script checks:
1. Table 2 (Prompt runs) - mean/median AQS
2. Reference baseline statistics
3. Fine-tuning results (Table 6)
4. AQS formula validation
5. Level counts
"""

import json
import statistics
from pathlib import Path
from collections import defaultdict

def load_jsonl(filepath):
    """Load JSONL file and return list of records."""
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def compute_stats(data, aqs_field='aqs'):
    """Compute mean and median AQS."""
    scores = []
    for record in data:
        # Try multiple field names
        score_value = None
        for field in [aqs_field, 'score', 'aqs', 'aqs_new']:
            if field in record and record[field] is not None:
                score_value = record[field]
                break

        if score_value is not None:
            # Handle both 0-1 and 0-100 scales
            if score_value > 1:  # Assume 0-100 scale, convert to 0-1
                score_value = score_value / 100.0
            scores.append(score_value)

    if not scores:
        return None, None, 0

    return statistics.mean(scores), statistics.median(scores), len(scores)

def compute_stats_by_level(data, aqs_field='aqs'):
    """Compute stats broken down by level."""
    by_level = defaultdict(list)

    for record in data:
        # Try multiple field names
        score_value = None
        for field in [aqs_field, 'score', 'aqs', 'aqs_new']:
            if field in record and record[field] is not None:
                score_value = record[field]
                break

        if score_value is not None:
            # Extract level from either 'level' field or task_id/id
            level = record.get('level')
            if not level:
                # Try to extract from task_id or id
                for id_field in ['task_id', 'id', 'kb_id']:
                    if id_field in record:
                        parts = record[id_field].split('_')
                        if len(parts) >= 3 and parts[1] == 'level':
                            level = f"level_{parts[2]}"
                            break

            if level:
                if score_value > 1:
                    score_value = score_value / 100.0
                by_level[level].append(score_value)

    results = {}
    for level, scores in sorted(by_level.items()):
        results[level] = {
            'mean': statistics.mean(scores),
            'median': statistics.median(scores),
            'count': len(scores)
        }

    return results

def verify_aqs_formula(data, sample_size=5):
    """Verify AQS computation on random samples."""
    import random
    # Look for records with ICE score (various field names)
    valid_records = [r for r in data if any(f in r for f in ['ice_score', 'ice_total', 'ice_correctness'])]
    if not valid_records:
        return []
    samples = random.sample(valid_records, min(sample_size, len(valid_records)))

    issues = []
    for sample in samples:
        # Get components (try multiple field names)
        ice = sample.get('ice_total') or sample.get('ice_score', 0)
        runtime = sample.get('runtime', 0)
        structure = sample.get('structure_score', 0)
        stated_aqs = sample.get('aqs') or sample.get('aqs_new', 0)

        # Normalize
        ice_norm = min(1.0, ice / 4.0) if ice is not None else 0
        runtime_norm = 1.0 / (1.0 + runtime) if runtime is not None and runtime >= 0 else 0
        struct_norm = structure if structure is not None else 0

        # Compute AQS (paper says 0.60 ICE, 0.25 runtime, 0.15 structure)
        computed_aqs = 100 * (0.60 * ice_norm + 0.25 * runtime_norm + 0.15 * struct_norm)

        # Compare (allow small floating point error)
        if abs(computed_aqs - stated_aqs) > 0.1:
            issues.append({
                'id': sample.get('id'),
                'stated': stated_aqs,
                'computed': computed_aqs,
                'ice': ice,
                'runtime': runtime,
                'structure': structure
            })

    return issues

print("="*80)
print("PAPER NUMBER VERIFICATION REPORT")
print("="*80)
print()

# Base path
base = Path("/Users/prashanthkambalapally/Documents/prashanth_demo3/sd12_generated_code_quality_llm")

# ============================================================================
# PART 1: VERIFY TABLE 2 (PROMPT RUNS)
# ============================================================================
print("PART 1: TABLE 2 VERIFICATION (Prompt Runs)")
print("-"*80)

table2_files = {
    'run_translate_jax_100.jsonl': {
        'paper_mean': 0.690,
        'paper_median': 0.760,
        'path': base / 'prompt_experiments/logs/run_translate_jax_100.jsonl'
    },
    'run_translate_jax_checklist_150.jsonl': {
        'paper_mean': 0.708,
        'paper_median': 0.699,
        'path': base / 'prompt_experiments/logs/run_translate_jax_checklist_150.jsonl'
    },
    'run_translate_jax_checklist_212_final.jsonl': {
        'paper_mean': 0.549,
        'paper_median': 0.697,
        'path': base / 'prompt_experiments/logs/run_translate_jax_checklist_212_final.jsonl'
    },
    'run_translate_jax_guardrails_212.jsonl': {
        'paper_mean': 0.569,
        'paper_median': 0.697,
        'path': base / 'prompt_experiments/logs/run_translate_jax_guardrails_212.jsonl'
    },
}

critical_errors = []
data_issues = []

for filename, info in table2_files.items():
    print(f"\n{filename}:")
    if not info['path'].exists():
        critical_errors.append(f"MISSING FILE: {filename}")
        print(f"  ❌ FILE NOT FOUND at {info['path']}")
        continue

    data = load_jsonl(info['path'])
    actual_mean, actual_median, count = compute_stats(data)

    print(f"  Paper claims: Mean={info['paper_mean']:.3f}, Median={info['paper_median']:.3f}")
    print(f"  Actual data:  Mean={actual_mean:.3f}, Median={actual_median:.3f} (n={count})")

    # Check for discrepancies (allow 0.001 tolerance)
    mean_diff = abs(actual_mean - info['paper_mean'])
    median_diff = abs(actual_median - info['paper_median'])

    if mean_diff > 0.001:
        critical_errors.append(f"{filename}: Mean mismatch - Paper={info['paper_mean']:.3f}, Actual={actual_mean:.3f}")
        print(f"  ⚠️  MEAN MISMATCH: Difference = {mean_diff:.4f}")
    else:
        print(f"  ✅ Mean verified")

    if median_diff > 0.001:
        critical_errors.append(f"{filename}: Median mismatch - Paper={info['paper_median']:.3f}, Actual={actual_median:.3f}")
        print(f"  ⚠️  MEDIAN MISMATCH: Difference = {median_diff:.4f}")
    else:
        print(f"  ✅ Median verified")

# ============================================================================
# PART 2: VERIFY REFERENCE BASELINE
# ============================================================================
print("\n\n" + "="*80)
print("PART 2: REFERENCE BASELINE VERIFICATION")
print("-"*80)

ref_file = base / 'prompt_experiments/results/kernelbench_inline_scored.jsonl'
print(f"\nFile: kernelbench_inline_scored.jsonl")

if not ref_file.exists():
    critical_errors.append("MISSING: kernelbench_inline_scored.jsonl")
    print("❌ FILE NOT FOUND")
else:
    ref_data = load_jsonl(ref_file)
    ref_mean, ref_median, ref_count = compute_stats(ref_data)

    print(f"\nOverall Stats:")
    print(f"  Paper claims: Mean=0.6963, Median=0.7000, n=212")
    print(f"  Actual data:  Mean={ref_mean:.4f}, Median={ref_median:.4f}, n={ref_count}")

    if abs(ref_mean - 0.6963) > 0.001:
        critical_errors.append(f"Reference mean mismatch: Paper=0.6963, Actual={ref_mean:.4f}")
        print(f"  ⚠️  MEAN MISMATCH")
    else:
        print(f"  ✅ Mean verified")

    if abs(ref_median - 0.7000) > 0.001:
        critical_errors.append(f"Reference median mismatch: Paper=0.7000, Actual={ref_median:.4f}")
        print(f"  ⚠️  MEDIAN MISMATCH")
    else:
        print(f"  ✅ Median verified")

    if ref_count != 212:
        critical_errors.append(f"Reference count mismatch: Paper=212, Actual={ref_count}")
        print(f"  ⚠️  COUNT MISMATCH")
    else:
        print(f"  ✅ Count verified")

    # Level-wise verification
    print(f"\nLevel-wise Stats:")
    by_level = compute_stats_by_level(ref_data)

    paper_levels = {
        'level_1': {'mean': 0.6973, 'count': 53},
        'level_2': {'mean': 0.6959, 'count': 98},
        'level_3': {'mean': 0.6968, 'count': 43},
        'level_4': {'mean': 0.6942, 'count': 18},
    }

    for level_key, paper_stats in paper_levels.items():
        if level_key in by_level:
            actual = by_level[level_key]
            print(f"\n  {level_key}:")
            print(f"    Paper: Mean={paper_stats['mean']:.4f}, n={paper_stats['count']}")
            print(f"    Actual: Mean={actual['mean']:.4f}, n={actual['count']}")

            if abs(actual['mean'] - paper_stats['mean']) > 0.001:
                critical_errors.append(f"{level_key} mean mismatch: Paper={paper_stats['mean']:.4f}, Actual={actual['mean']:.4f}")
                print(f"    ⚠️  MEAN MISMATCH")
            else:
                print(f"    ✅ Mean verified")

            if actual['count'] != paper_stats['count']:
                critical_errors.append(f"{level_key} count mismatch: Paper={paper_stats['count']}, Actual={actual['count']}")
                print(f"    ⚠️  COUNT MISMATCH")
            else:
                print(f"    ✅ Count verified")
        else:
            critical_errors.append(f"Missing {level_key} in reference data")
            print(f"\n  {level_key}: ❌ NOT FOUND IN DATA")

# ============================================================================
# PART 3: VERIFY FINE-TUNING RESULTS (THE 0.783 vs 0.784 ISSUE)
# ============================================================================
print("\n\n" + "="*80)
print("PART 3: FINE-TUNING RESULTS VERIFICATION")
print("-"*80)

ft_file = base / 'prompt_experiments/logs/run_ft_gpt4omini_full.jsonl'
print(f"\nFile: run_ft_gpt4omini_full.jsonl")

if not ft_file.exists():
    # Try alternative locations
    alt_paths = [
        base / 'results_summary/finetune_runs/run_ft_gpt4omini_full.jsonl',
        base / 'fine-tuning/results/run_ft_gpt4omini_full.jsonl',
    ]

    for alt in alt_paths:
        if alt.exists():
            ft_file = alt
            print(f"  (Found at alternative location: {alt})")
            break

    if not ft_file.exists():
        critical_errors.append("MISSING: Fine-tuning results file")
        print("  ❌ FILE NOT FOUND (tried multiple locations)")
else:
    ft_data = load_jsonl(ft_file)
    ft_mean, ft_median, ft_count = compute_stats(ft_data)
    ft_by_level = compute_stats_by_level(ft_data)

    print(f"\nOverall Fine-Tuning Stats:")
    print(f"  Paper claims: Mean=0.679, Median=0.700")
    print(f"  Actual data:  Mean={ft_mean:.4f}, Median={ft_median:.4f}, n={ft_count}")

    if abs(ft_mean - 0.679) > 0.001:
        data_issues.append(f"FT overall mean mismatch: Paper=0.679, Actual={ft_mean:.4f}")
        print(f"  ⚠️  MEAN MISMATCH")
    else:
        print(f"  ✅ Mean verified")

    print(f"\nLevel-wise Fine-Tuning Stats (THE CRITICAL 0.783 vs 0.784 CHECK):")

    # Paper Table 6 claims
    paper_ft_levels = {
        'level_1': 0.784,  # Table says 0.784
        'level_2': 0.686,
        'level_3': 0.592,
        'level_4': 0.550,
    }

    # Paper TEXT says L1 is 0.783
    print(f"\n  ⚠️  INCONSISTENCY IN PAPER:")
    print(f"    Table 6 shows L1 = 0.784")
    print(f"    Section text says L1 = 0.783")
    print(f"    Which is correct? Let's check the data...")

    for level_key, paper_mean in paper_ft_levels.items():
        if level_key in ft_by_level:
            actual = ft_by_level[level_key]
            print(f"\n  {level_key}:")
            print(f"    Paper (Table 6): {paper_mean:.3f}")
            print(f"    Actual data:     {actual['mean']:.4f}")

            # Check against 0.783 as well for L1
            if level_key == 'level_1':
                text_claim = 0.783
                print(f"    Paper (text):    {text_claim:.3f}")

                if abs(actual['mean'] - 0.784) < abs(actual['mean'] - 0.783):
                    print(f"    ✅ Data matches TABLE value (0.784), not text (0.783)")
                    critical_errors.append("L1 FT result: Paper text says 0.783 but table says 0.784. Data confirms TABLE is correct at 0.784")
                elif abs(actual['mean'] - 0.783) < 0.001:
                    print(f"    ✅ Data matches TEXT value (0.783), not table (0.784)")
                    critical_errors.append("L1 FT result: Paper table says 0.784 but text says 0.783. Data confirms TEXT is correct at 0.783")
                else:
                    critical_errors.append(f"L1 FT result: Neither paper value matches! Table=0.784, Text=0.783, Actual={actual['mean']:.4f}")
            else:
                if abs(actual['mean'] - paper_mean) > 0.001:
                    critical_errors.append(f"{level_key} FT mean mismatch: Paper={paper_mean:.3f}, Actual={actual['mean']:.4f}")
                    print(f"    ⚠️  MISMATCH")
                else:
                    print(f"    ✅ Verified")

# ============================================================================
# PART 4: AQS FORMULA VALIDATION
# ============================================================================
print("\n\n" + "="*80)
print("PART 4: AQS FORMULA VALIDATION")
print("-"*80)

if ref_file.exists():
    ref_data = load_jsonl(ref_file)
    aqs_issues = verify_aqs_formula(ref_data, sample_size=10)

    if aqs_issues:
        print(f"\n❌ Found {len(aqs_issues)} AQS calculation discrepancies:")
        for issue in aqs_issues[:5]:  # Show first 5
            print(f"\n  ID: {issue['id']}")
            print(f"    Stated AQS: {issue['stated']:.2f}")
            print(f"    Computed:   {issue['computed']:.2f}")
            print(f"    Components: ICE={issue['ice']}, runtime={issue['runtime']}, structure={issue['structure']}")
            data_issues.append(f"AQS formula mismatch in {issue['id']}")
    else:
        print("\n✅ All sampled AQS calculations are correct!")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n\n" + "="*80)
print("SUMMARY")
print("="*80)

print(f"\n🔴 CRITICAL ERRORS ({len(critical_errors)}):")
if critical_errors:
    for i, error in enumerate(critical_errors, 1):
        print(f"  {i}. {error}")
else:
    print("  None! ✅")

print(f"\n🟡 DATA INCONSISTENCIES ({len(data_issues)}):")
if data_issues:
    for i, issue in enumerate(data_issues, 1):
        print(f"  {i}. {issue}")
else:
    print("  None! ✅")

print("\n" + "="*80)
print("Verification complete!")
print("="*80)
