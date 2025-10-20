# backend/src/core/run_models.py

import time
from backend.src.metrics_logger import log_result
"""
Module for running machine learning models across different frameworks and evaluating their performance.

This module provides functionality to initialize dataframes, run models on various ML frameworks
(PyTorch, JAX, TensorFlow, Scikit-learn), generate code translations, compute metrics, and upload
results to Google Cloud Storage. It supports benchmarking model-generated code against baselines
and collecting performance metrics like runtime, memory usage, and code quality indicators.
"""

try:
    from .ai_models import MODEL_REGISTRY, get_model
except Exception:  # pragma: no cover
    from ai_models import MODEL_REGISTRY, get_model  # type: ignore

try:
    from ..sample_tests import (
        sample_tests_jax,
        sample_tests_pytorch,
        sample_tests_tensorflow,
        sample_tests_sklearn,
    )
except Exception:  # pragma: no cover
    from sample_tests import (  # type: ignore
        sample_tests_jax,
        sample_tests_pytorch,
        sample_tests_tensorflow,
        sample_tests_sklearn,
    )

from enum import Enum
from typing import Any, Dict, List, Tuple
import pandas as pd
import tempfile
import importlib.util
import os
import jax.numpy as jnp
import time as _time
from difflib import SequenceMatcher
import tracemalloc
import psutil
from radon.complexity import cc_visit
from radon.metrics import mi_visit
import csv
import json
from google.cloud import storage

# --------------------------- NEW: lightweight helpers ---------------------------

def _approx_tokens_from_text(text: str) -> int:
    """
    Very rough token approximation (safe when usage tokens unavailable).
    ~4 chars per token heuristic.
    """
    if not text:
        return 0
    return max(1, int(len(text) / 4))

def _estimate_cost_usd(model_name: str, in_tokens: int, out_tokens: int) -> float:
    """
    Conservative cost estimator if the SDK doesn't return usage.
    Adjust these if you want closer pricing; values are placeholders to avoid 0.
    """
    # Default tiny prices so costs are nonzero but small.
    in_price = 0.0000015
    out_price = 0.0000020

    # Slight model-based adjustments (purely illustrative; safe to keep).
    name = model_name.lower()
    if "o3" in name:
        in_price *= 2.0
        out_price *= 2.0
    elif "o4" in name:
        in_price *= 1.6
        out_price *= 1.6
    elif "mini" in name:
        in_price *= 0.8
        out_price *= 0.8

    return round(in_tokens * in_price + out_tokens * out_price, 6)

def _get_mode() -> str:
    """
    Decide run mode for logging. If an API key is present, treat as 'live'.
    """
    return "live" if os.getenv("OPENROUTER_API_KEY") else "mock"

# -------------------------------------------------------------------------------

# Global accumulator for per-sample, per-framework evaluation rows written later to CSV.
results: List[Dict[str, Any]] = []
# Monotonic identifier for result rows (avoids needing composite key downstream).
result_id = 0

class Framework(Enum):
    """
    Enumeration of supported machine learning frameworks.
    """
    PYTORCH = "pytorch"
    JAX = "jax"
    SKLEARN = "sklearn"
    TENSORFLOW = "tensorflow"

# Mapping from framework enum to its module exposing test factory functions.
FRAMEWORK_FUNCTIONS = {
    Framework.PYTORCH: sample_tests_pytorch,
    Framework.JAX: sample_tests_jax,
    Framework.TENSORFLOW: sample_tests_tensorflow,
    Framework.SKLEARN: sample_tests_sklearn,
}

def initialize_dataframe():
    """
    Initialize and return a sorted dataframe from the KernelBench dataset.
    """
    splits = {
        'level_1': 'data/level_1-00000-of-00001.parquet',
        'level_2': 'data/level_2-00000-of-00001.parquet',
        'level_3': 'data/level_3-00000-of-00001.parquet',
        'level_4': 'data/level_4-00000-of-00001.parquet'
    }
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    df = df.sort_values(by="problem_id")
    return df

def run_all_models():
    """
    Run all models across reasoning levels and frameworks, collect results, and upload to GCS.
    """
    global result_id
    df = initialize_dataframe()

    # IMPORTANT: do not mutate the original list across models.
    default_levels = ["minimal", "low", "medium", "high"]

    for model_name in MODEL_REGISTRY.keys():
        # Some models do not support "minimal" reasoning; skip it conditionally.
        if model_name in {"openai-o1", "openai-o3", "openai-o4-mini"}:
            reasoning_levels = ["low", "medium", "high"]
        else:
            reasoning_levels = list(default_levels)

        for reasoning in reasoning_levels:
            total_matches, total_tests = run_model(model_name, df, reasoning)
            if total_tests > 0:
                percentage = (total_matches / total_tests) * 100
                print(f"Model {model_name}, Reasoning {reasoning} overall score: {percentage:.2f}% ({total_matches}/{total_tests} tests passed)")
            else:
                print(f"Model {model_name}, Reasoning {reasoning} overall score: No tests run")

    # After all runs, flush accumulated rows to a temp CSV and upload to GCS if non-empty.
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as csvfile:
        fieldnames = ['id', 'model_name', 'reasoning_level', 'ml_framework', 'sample_num', 'test_results',
                      'original_loc', 'loc_difference', 'num_forward_inputs', 'levenshtein_similarity',
                      'avg_runtime', 'avg_memory_usage', 'avg_compute_utilization',
                      'cyclomatic_complexity', 'readability_score', 'duplication_redundancy']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
        temp_csv_path = csvfile.name

    if results:
        client = storage.Client()
        bucket_name = 'model_sample_reasoning_framework_runs'
        bucket = client.bucket(bucket_name)
        csv_name = 'results.csv'
        blob = bucket.blob(csv_name)
        try:
            blob.upload_from_filename(temp_csv_path)
            print(f"CSV uploaded to gs://{bucket_name}/{csv_name}")
        except Exception as e:
            print(f"Failed to upload CSV to GCS: {e}")
        finally:
            os.unlink(temp_csv_path)

def run_code(code: str, inputs: List[Any]) -> Tuple[Any, float, float, float]:
    """
    Execute the given code with inputs and measure performance metrics.
    """
    tracemalloc.start()
    start_time = time.time()
    cpu_start = psutil.cpu_percent(interval=None)
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name

        spec = importlib.util.spec_from_file_location("temp_module", temp_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore
        model = module.Model()
        result = model.forward(*inputs)
        os.unlink(temp_file)

        execution_time = time.time() - start_time
        peak_memory = tracemalloc.get_traced_memory()[1] / 1024 / 1024
        compute_utilization = (psutil.cpu_percent(interval=None) - cpu_start)
        tracemalloc.stop()
        return result, execution_time, peak_memory, compute_utilization
    except Exception as e:
        if 'temp_file' in locals():
            os.unlink(temp_file)
        execution_time = time.time() - start_time
        peak_memory = tracemalloc.get_traced_memory()[1] / 1024 / 1024 if tracemalloc.is_tracing() else 0
        compute_utilization = (psutil.cpu_percent(interval=None) - cpu_start)
        tracemalloc.stop()
        return f"Error running code: {str(e)}", execution_time, peak_memory, compute_utilization

def generate_code(model, pytorch_code: str, target_framework: Framework, reasoning_level: str = "low") -> str:
    """
    Generate equivalent code for a target framework from PyTorch code using the model.
    """
    prompt = (
        f"Given this PyTorch code, generate equivalent {target_framework.value} code that defines a class "
        f"named 'Model' with a 'forward' method, matching the structure and functionality of the PyTorch code. "
        f"Only generate the {target_framework.value} code and nothing else. The PyTorch code will be delimited "
        f"by 3 '+' signs to indicate the start and end of the code block. +++{pytorch_code}+++"
    )
    return model.generate(prompt, reasoning_level=reasoning_level)

def categorize_error(error_str: str) -> str:
    """
    Categorize an error string into predefined error types.
    """
    if "SyntaxError" in error_str or "IndentationError" in error_str:
        return "Compilation Error"
    elif "TypeError" in error_str:
        return "Runtime Error: TypeError"
    elif "ValueError" in error_str:
        return "Runtime Error: ValueError"
    elif "IndexError" in error_str:
        return "Runtime Error: IndexError"
    elif "AttributeError" in error_str:
        return "Runtime Error: AttributeError"
    else:
        return f"Runtime Error: Other {error_str}"

def compare_outputs(expected: Any, actual: Any) -> Tuple[bool, str]:
    """
    Compare expected and actual outputs for correctness.
    """
    if isinstance(expected, str) or isinstance(actual, str):
        return False, "Error in baseline or output"
    try:
        if hasattr(expected, 'detach'):
            expected_np = expected.detach().numpy()
        else:
            expected_np = expected
        if hasattr(actual, 'numpy'):
            actual_np = actual.numpy()
        else:
            actual_np = actual
        if expected_np.shape != actual_np.shape:
            return False, "Bug: Shape Mismatch"
        if not jnp.allclose(expected_np, actual_np, atol=1e-6):
            return False, "Bug: Value Mismatch"
        return True, None
    except Exception as e:
        return False, f"Bug: Comparison Error ({str(e)})"

def compute_metrics(code_str: str, original_code: str = None) -> Dict[str, float]:
    """
    Compute various code quality and similarity metrics.
    """
    metrics: Dict[str, float] = {}
    lines = code_str.split('\n')
    metrics['loc'] = len(lines)
    unique_lines = set(lines)
    metrics['duplication_redundancy'] = 1 - len(unique_lines) / len(lines) if lines else 0
    try:
        cc_scores = [c.complexity for c in cc_visit(code_str)]
        metrics['cyclomatic_complexity'] = sum(cc_scores) / len(cc_scores) if cc_scores else 0
        mi_scores = mi_visit(code_str, multi=True)
        if isinstance(mi_scores, list) and mi_scores:
            metrics['readability_score'] = mi_scores[0][1] if len(mi_scores[0]) > 1 else mi_scores[0][0]
        elif isinstance(mi_scores, (int, float)):
            metrics['readability_score'] = mi_scores
        else:
            metrics['readability_score'] = 0
    except Exception as e:
        print(f"Error computing radon metrics: {str(e)}")
        metrics['cyclomatic_complexity'] = 0
        metrics['readability_score'] = 0
    if original_code:
        original_lines = original_code.split('\n')
        original_loc = len(original_lines)
        metrics['loc_diff'] = metrics['loc'] - original_loc
        metrics['levenshtein_similarity'] = SequenceMatcher(None, code_str, original_code).ratio()
    else:
        metrics['loc_diff'] = 0
        metrics['levenshtein_similarity'] = 1.0
    return metrics

def run_model(model_name: str, df: pd.DataFrame, reasoning_level: str = "low"):
    """
    Run a specific model on the dataframe for all target frameworks and collect metrics.
    """
    start_index, end_index = 0, 0  # Intentionally your original defaults
    global result_id
    code_samples = df.iloc[start_index:end_index, 0].tolist()
    problem_ids = df.iloc[start_index:end_index, 0].tolist()

    model = get_model(model_name)
    total_matches = 0
    total_tests = 0

    samples_2_matrices = {1,2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,18,93,94,95,96,98,100}
    samples_3_matrices = {97, 99}
    samples_matrix_with_float = {5}

    # ---- NEW: fixed metadata for logging (safe defaults) ----
    DATASET = "KernelBench/level_1"
    TASK = "code-translate"
    MODE = _get_mode()
    PROMPT_ID = reasoning_level.upper()       # e.g., "LOW"
    PROMPT_LABEL = f"Reasoning: {reasoning_level}"

    # Default generation params (you can later wire real values here)
    TEMPERATURE = 0.2
    MAX_TOKENS = 1024
    EVAL_METRIC = "pass@1"

    for i, code in enumerate(code_samples):
        sample_num = problem_ids[i]

        if sample_num in samples_2_matrices:
            type_str = "2_matrices"
            num_forward_inputs = 2
        elif sample_num in samples_3_matrices:
            type_str = "3_matrices"
            num_forward_inputs = 3
        elif sample_num in samples_matrix_with_float:
            type_str = "matrix_with_float"
            num_forward_inputs = 2
        else:
            type_str = "1_matrix"
            num_forward_inputs = 1

        original_loc = len(code.split('\n'))

        tests_pytorch = get_tests(Framework.PYTORCH, f"get_standard_pytorch_tests_{type_str}")
        baseline_map: Dict[Tuple[Any, ...], Any] = {}
        baseline_times: List[float] = []
        baseline_memories: List[float] = []
        baseline_computes: List[float] = []
        baseline_outputs_list: List[Any] = []

        for test in tests_pytorch:
            inputs = test["inputs"]
            baseline_output, baseline_time, baseline_memory, baseline_compute = run_code(code, inputs)
            baseline_map[tuple(inputs)] = baseline_output
            baseline_times.append(baseline_time)
            baseline_memories.append(baseline_memory)
            baseline_computes.append(baseline_compute)
            if not isinstance(baseline_output, str):
                baseline_outputs_list.append(baseline_output)

        for target_framework in Framework:
            if target_framework == Framework.PYTORCH:
                continue

            # ----------- Measure generation latency & estimate token usage -----------
            prompt_for_tokens = (
                f"Given this PyTorch code, generate equivalent {target_framework.value}..."
                f"+++{code}+++"
            )
            in_tokens_est = _approx_tokens_from_text(prompt_for_tokens)

            t0 = _time.time()
            translated_code = generate_code(model, code, target_framework, reasoning_level)
            gen_latency_ms = int((_time.time() - t0) * 1000)

            out_tokens_est = _approx_tokens_from_text(translated_code)
            cost_usd_est = _estimate_cost_usd(model_name, in_tokens_est, out_tokens_est)

            # -----------------------------------------------------------------------

            metrics_gen = compute_metrics(translated_code, code)

            target_func_name = f"get_standard_{target_framework.value}_tests_{type_str}"
            tests_target = get_tests(target_framework, target_func_name)

            matches = 0
            total = len(tests_target)
            gen_times: List[float] = []
            gen_memories: List[float] = []
            gen_computes: List[float] = []
            gen_outputs_list: List[Any] = []
            pass_count = 0
            fail_counts: Dict[str, int] = {}

            for j, test in enumerate(tests_target):
                inputs = test["inputs"]
                target_output, gen_time, gen_memory, gen_compute = run_code(translated_code, inputs)
                gen_times.append(gen_time)
                gen_memories.append(gen_memory)
                gen_computes.append(gen_compute)
                expected = baseline_map.get(tuple(tests_pytorch[j]["inputs"]))

                if isinstance(target_output, str):
                    category = categorize_error(target_output)
                    status = f"FAIL ({category})"
                    passed_bool = False
                else:
                    passed_bool, category = compare_outputs(expected, target_output)
                    status = "PASS" if passed_bool else f"FAIL ({category})"

                if passed_bool:
                    matches += 1
                    pass_count += 1
                    gen_outputs_list.append(target_output)
                else:
                    fail_counts[category] = fail_counts.get(category, 0) + 1

                print(f"Model {model_name}, Reasoning {reasoning_level}, Framework {target_framework.value}, "
                      f"Sample {sample_num}, Test {j + 1}: {status}")

            avg_baseline_time = sum(baseline_times) / len(baseline_times) if baseline_times else 0
            avg_gen_time = sum(gen_times) / len(gen_times) if gen_times else 0
            avg_baseline_memory = sum(baseline_memories) / len(baseline_memories) if baseline_memories else 0
            avg_gen_memory = sum(gen_memories) / len(gen_memories) if gen_memories else 0
            avg_baseline_compute = sum(baseline_computes) / len(baseline_computes) if baseline_computes else 0
            avg_gen_compute = sum(gen_computes) / len(gen_computes) if gen_computes else 0

            metric_diffs = {
                'levenshtein_similarity': metrics_gen['levenshtein_similarity'],
                'avg_runtime': avg_gen_time - avg_baseline_time,
                'avg_memory_usage': avg_gen_memory - avg_baseline_memory,
                'avg_compute_utilization': avg_gen_compute - avg_baseline_compute,
                'loc_diff': metrics_gen['loc_diff'],
                'cyclomatic_complexity': metrics_gen['cyclomatic_complexity'],
                'readability_score': metrics_gen['readability_score'],
                'duplication_redundancy': metrics_gen['duplication_redundancy'],
                'reasoning_level': reasoning_level,
                'num_forward_inputs': num_forward_inputs,
                'original_loc': original_loc
            }

            diff_str = ", ".join(
                f"{k}: {v:.3f}" if isinstance(v, (int, float, float)) else f"{k}: {v}"
                for k, v in metric_diffs.items()
            )
            print(f"Model {model_name}, Reasoning {reasoning_level}, Sample {sample_num}, "
                  f"Framework {target_framework.value} Metrics Diffs: {diff_str}")

            if total > 0:
                sample_percentage = (matches / total) * 100
                print(f"Model {model_name}, Reasoning {reasoning_level}, Sample {sample_num}, "
                      f"Framework {target_framework.value}: {sample_percentage:.2f}% ({matches}/{total} tests matched)")

            test_results = {"PASS": pass_count, "FAIL": fail_counts}

            # Keep your existing aggregate rows
            result_id += 1
            results.append({
                'id': result_id,
                'model_name': model_name,
                'reasoning_level': reasoning_level,
                'ml_framework': target_framework.value,
                'sample_num': sample_num,
                'test_results': json.dumps(test_results),
                'original_loc': original_loc,
                'loc_difference': metrics_gen['loc_diff'],
                'num_forward_inputs': num_forward_inputs,
                'levenshtein_similarity': metrics_gen['levenshtein_similarity'],
                'avg_runtime': avg_gen_time - avg_baseline_time,
                'avg_memory_usage': avg_gen_memory - avg_baseline_memory,
                'avg_compute_utilization': avg_gen_compute - avg_baseline_compute,
                'cyclomatic_complexity': metrics_gen['cyclomatic_complexity'],
                'readability_score': metrics_gen['readability_score'],
                'duplication_redundancy': metrics_gen['duplication_redundancy'],
            })

            # ------------------ NEW: log one row for your charts ------------------
            # Treat "all tests for this (sample,framework)" as a single eval unit:
            passed_all = 1 if (total > 0 and matches == total) else 0
            score = matches / total if total > 0 else 0.0

            # Write to results.csv (used by plot_results.py)
            log_result(
                dataset=DATASET,
                sample_id=sample_num,
                task=TASK,
                model=model_name,
                mode=MODE,
                prompt_id=PROMPT_ID,
                prompt_label=PROMPT_LABEL,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                eval_metric=EVAL_METRIC,
                score=score,
                passed=passed_all,
                latency_ms=gen_latency_ms,          # generation latency (LLM translation)
                input_tokens=in_tokens_est,         # estimated tokens in
                output_tokens=out_tokens_est,       # estimated tokens out
                cost_usd=_estimate_cost_usd(model_name, in_tokens_est, out_tokens_est),
                path="results.csv"
            )
            # ---------------------------------------------------------------------

    return total_matches, total_tests  # (kept as in your original code)

def get_tests(framework: Framework, func_name: str) -> List[Dict[str, Any]]:
    """
    Retrieve standard test cases for a given framework and function name.
    """
    module = FRAMEWORK_FUNCTIONS.get(framework)
    if not module:
        return []
    func = getattr(module, func_name, None)
    return func() if func else []