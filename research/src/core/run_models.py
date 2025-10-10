"""
Module for running machine learning models across different frameworks and evaluating their performance.

This module provides functionality to initialize dataframes, run models on various ML frameworks
(PyTorch, JAX, TensorFlow, Scikit-learn), generate code translations, compute metrics, and upload
results to Google Cloud Storage. It supports benchmarking model-generated code against baselines
and collecting performance metrics like runtime, memory usage, and code quality indicators.
"""

try:
    from .ai_models import MODEL_REGISTRY, get_model
except Exception:  
    from ai_models import MODEL_REGISTRY, get_model  

try:
    from ..sample_tests import (
        sample_tests_jax,
        sample_tests_pytorch,
        sample_tests_tensorflow,
        sample_tests_sklearn,
    )
except Exception:
    from sample_tests import (  # fallback when core is top-level
        sample_tests_jax,
        sample_tests_pytorch,
        sample_tests_tensorflow,
        sample_tests_sklearn,
    )

from enum import Enum
from typing import Any, Dict, List
import pandas as pd
import tempfile
import importlib.util
import os
import jax.numpy as jnp
import time
from difflib import SequenceMatcher
import tracemalloc
import psutil
from radon.complexity import cc_visit
from radon.metrics import mi_visit
import csv
import json
from google.cloud import storage
from pathlib import Path

# 25.39 - 7.33 -> 18.06 dollars
# 3:23 - 5:14 -> 111 minutes

# Global accumulator for per-sample, per-framework evaluation rows written later to CSV.
results = []
# Monotonic identifier for result rows (avoids needing composite key downstream).
result_id = 0

class Framework(Enum):
    """
    Enumeration of supported machine learning frameworks.
    
    Attributes:
        PYTORCH: Represents PyTorch framework.
        JAX: Represents JAX framework.
        SKLEARN: Represents Scikit-learn framework.
        TENSORFLOW: Represents TensorFlow framework.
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
    
    Loads the level_1 split of the dataset, sorts it by 'problem_id', and returns the dataframe.
    
    Returns:
        pd.DataFrame: The initialized and sorted dataframe containing code samples.
    """
    # Load only level_1 split (could be parameterized later for broader coverage).
    # Sorting ensures deterministic ordering across runs (important for reproducibility).
    splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    # sort the rows in the dataframe by the problem_id column
    df = df.sort_values(by="problem_id")
    return df

def run_all_models():
    """
    Run all models across reasoning levels and frameworks, collect results, and upload to GCS.
    
    Iterates over all models in MODEL_REGISTRY, runs them for each reasoning level, aggregates
    results, and uploads a CSV summary to Google Cloud Storage if results exist.
    
    Note:
        Terminates early if testing mode is enabled in the commented block.
    """
    # Orchestrator: iterates (model x reasoning_level) then defers to run_model for heavy lifting.
    global result_id
    df = initialize_dataframe()
    reasoning_levels = ["minimal", "low", "medium", "high"]
    for model_name in MODEL_REGISTRY.keys():
        # Some models do not support "minimal" reasoning; skip it conditionally.
        if model_name == "openai-o1" or model_name == "openai-o3" or model_name == "openai-o4-mini":
            reasoning_levels = ["low", "medium", "high"]
        for reasoning in reasoning_levels:
            total_matches, total_tests = run_model(model_name, df, reasoning)
            # total_matches / total_tests are currently placeholders (not incremented inside run_model);
            # left intact to avoid unintended semantic change—could be wired in future.
            if total_tests > 0:
                percentage = (total_matches / total_tests) * 100
                print(f"Model {model_name}, Reasoning {reasoning} overall score: {percentage:.2f}% ({total_matches}/{total_tests} tests passed)")
            else:
                print(f"Model {model_name}, Reasoning {reasoning} overall score: No tests run")
    
    # After all runs, flush accumulated rows to a temp CSV and upload to GCS if non-empty.
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as csvfile:
        fieldnames = ['id', 'model_name', 'reasoning_level', 'ml_framework', 'sample_num', 'test_results', 'original_loc', 'loc_difference', 'num_forward_inputs', 'levenshtein_similarity', 'avg_runtime', 'avg_memory_usage', 'avg_compute_utilization', 'cyclomatic_complexity', 'readability_score', 'duplication_redundancy', 'prompt', 'generated_code', 'api_reasoning_level', 'generation_time', 'prompt_tokens', 'completion_tokens', 'total_tokens']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
        temp_csv_path = csvfile.name
    
    # Upload to GCS with local fallback
    # if there's at least one row of data
    if results:
        csv_name = 'jax_samples_1-10.csv'
        
        # Try GCS upload first
        try:
            client = storage.Client()
            bucket_name = 'model_sample_reasoning_framework_runs'  
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(csv_name)
            blob.upload_from_filename(temp_csv_path)
            print(f"CSV uploaded to gs://{bucket_name}/{csv_name}")
        except Exception as e:
            print(f"Failed to upload CSV to GCS: {e}")
            print("Saving CSV file locally instead...")
            
            # Fallback: save to local directory
            local_results_dir = Path("./results")
            local_results_dir.mkdir(exist_ok=True)
            local_csv_path = local_results_dir / csv_name
            
            try:
                # Copy temp file to local results directory
                import shutil
                shutil.copy2(temp_csv_path, local_csv_path)
                print(f"CSV saved locally at: {local_csv_path.absolute()}")
            except Exception as local_e:
                print(f"Failed to save CSV locally: {local_e}")
                print(f"Temp CSV file remains at: {temp_csv_path}")
                return  # Don't delete temp file if local save fails
        finally:
            # Clean up temp file only if we successfully saved it elsewhere
            try:
                os.unlink(temp_csv_path)
            except Exception:
                pass

def run_code(code: str, inputs: List[Any]) -> tuple[Any, float, float, float]:
    """
    Execute the given code with inputs and measure performance metrics.
    
    Args:
        code (str): The Python code string to execute, defining a 'Model' class with a 'forward' method.
        inputs (List[Any]): List of inputs to pass to the model's forward method.
    
    Returns:
        tuple[Any, float, float, float]: A tuple containing:
            - result: The output of the model's forward method or an error string.
            - execution_time: Time taken to execute in seconds.
            - peak_memory: Peak memory usage in MB.
            - compute_utilization: CPU utilization percentage.
    """
    # Executes arbitrary model code in an ephemeral temp module:
    # 1. Writes code to temp file
    # 2. Imports it dynamically
    # 3. Instantiates Model() and invokes forward(*inputs)
    # Resource metrics captured:
    # - Execution wall time
    # - Peak Python-level memory via tracemalloc
    # - CPU utilization delta sampled before/after (coarse; single-process perspective)
    # NOTE: No sandboxing—assumes trusted code or isolated environment.
    tracemalloc.start()
    start_time = time.time()
    cpu_start = psutil.cpu_percent(interval=None)  # Instantaneous baseline snapshot.
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name
        
        spec = importlib.util.spec_from_file_location("temp_module", temp_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  
        model = module.Model()
        result = model.forward(*inputs) 
        os.unlink(temp_file)
        execution_time = time.time() - start_time
        peak_memory = tracemalloc.get_traced_memory()[1] / 1024 / 1024  # MB
        compute_utilization = (psutil.cpu_percent(interval=None) - cpu_start)  # Delta (may be negative/noisy).
        tracemalloc.stop()
        return result, execution_time, peak_memory, compute_utilization
    except Exception as e:
        # On error, still report partial metrics so caller can categorize failure.
        # Ensure temp file cleanup even under exceptions.
        if 'temp_file' in locals():
            os.unlink(temp_file)
        execution_time = time.time() - start_time
        peak_memory = tracemalloc.get_traced_memory()[1] / 1024 / 1024 if tracemalloc.is_tracing() else 0
        compute_utilization = (psutil.cpu_percent(interval=None) - cpu_start)
        tracemalloc.stop()
        return f"Error running code: {str(e)}", execution_time, peak_memory, compute_utilization

def generate_code(model, pytorch_code: str, target_framework: Framework, reasoning_level: str = "low") -> tuple[str, dict]:
    """
    Generate equivalent code for a target framework from PyTorch code using the model.
    
    Args:
        model: The AI model instance used for code generation.
        pytorch_code (str): The original PyTorch code string.
        target_framework (Framework): The target ML framework enum.
        reasoning_level (str, optional): The reasoning level for generation (default: "low").
    
    Returns:
        tuple[str, dict]: The generated code string and API call metadata.
    """
    # Prompt instructs model to emit ONLY target framework code defining `Model.forward`.
    # Delimiters (+++) reduce accidental prompt injection by making code boundaries explicit.
    prompt = f"Given this PyTorch code, generate equivalent {target_framework.value} code that defines a class named 'Model' with a 'forward' method, matching the structure and functionality of the PyTorch code. Only generate the {target_framework.value} code and nothing else. The PyTorch code will be delimited by 3 '+' signs to indicate the start and end of the code block. +++{pytorch_code}+++"
    
    # Track generation time and capture API metadata
    start_time = time.time()
    generated_code = model.generate(prompt, reasoning_level=reasoning_level)
    generation_time = time.time() - start_time
    
    # Collect API call metadata
    api_metadata = {
        'prompt': prompt,
        'generated_code': generated_code,
        'api_reasoning_level': reasoning_level,
        'generation_time': generation_time,
        'prompt_tokens': len(prompt.split()),  # Rough token estimation
        'completion_tokens': len(generated_code.split()) if isinstance(generated_code, str) else 0,
        'total_tokens': len(prompt.split()) + (len(generated_code.split()) if isinstance(generated_code, str) else 0)
    }
    
    return generated_code, api_metadata

def categorize_error(error_str: str) -> str:
    """
    Categorize an error string into predefined error types.
    
    Args:
        error_str (str): The error message string.
    
    Returns:
        str: The categorized error type (e.g., "Compilation Error", "Runtime Error: TypeError").
    """
    # Lightweight heuristic bucketing to simplify downstream failure analytics.
    # Falls through to generic bucket embedding original message when no specific pattern matches.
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
        return "Runtime Error: Other {0}".format(error_str)

def compare_outputs(expected: Any, actual: Any) -> tuple[bool, str]:
    """
    Compare expected and actual outputs for correctness.
    
    Args:
        expected (Any): The expected output from the baseline (PyTorch).
        actual (Any): The actual output from the generated code.
    
    Returns:
        tuple[bool, str]: A tuple containing:
            - passed: True if outputs match, False otherwise.
            - category: Description of the mismatch or None if passed.
    """
    # Normalizes possible tensor-like objects to numpy arrays for shape + numerical closeness checks.
    # Two-phase validation:
    # 1. Shape equality
    # 2. Value proximity via allclose (strict tolerance 1e-6).
    # Returns (False, category) with specific mismatch reason for analytics.
    if isinstance(expected, str) or isinstance(actual, str):
        return False, "Error in baseline or output"
    try:
        # Try to convert expected to numpy if it's a tensor
        if hasattr(expected, 'detach'):
            expected_np = expected.detach().numpy()
        else:
            expected_np = expected
        # Assume actual is array-like; convert if needed
        if hasattr(actual, 'numpy'):
            actual_np = actual.numpy()
        else:
            actual_np = actual
        if expected_np.shape != actual_np.shape:
            # Shape mismatch indicates structural translation bug.
            return False, "Bug: Shape Mismatch"
        if not jnp.allclose(expected_np, actual_np, atol=1e-6):
            # Value mismatch—logic or numerical drift.
            return False, "Bug: Value Mismatch"
        return True, None
    except Exception as e:
        return False, f"Bug: Comparison Error ({str(e)})"

def compute_metrics(code_str: str, original_code: str = None) -> Dict[str, float]:
    """
    Compute various code quality and similarity metrics.
    
    Args:
        code_str (str): The generated code string.
        original_code (str, optional): The original code string for comparison.
    
    Returns:
        Dict[str, float]: A dictionary of metrics including LOC, duplication redundancy,
            cyclomatic complexity, readability score, LOC difference, and Levenshtein similarity.
    """
    # Produces structural + similarity metrics:
    # - loc: raw line count
    # - duplication_redundancy: fraction of repeated lines
    # - cyclomatic_complexity (avg across code objects)
    # - readability_score (radon MI; fallback 0 on failure)
    # - loc_diff & Levenshtein similarity when original provided
    # Fail-soft: Any radon failure zeros relevant metrics but does not raise.
    metrics = {}
    lines = code_str.split('\n')
    metrics['loc'] = len(lines)
    unique_lines = set(lines)
    metrics['duplication_redundancy'] = 1 - len(unique_lines) / len(lines) if lines else 0
    try:
        cc_scores = [complexity.complexity for complexity in cc_visit(code_str)]
        metrics['cyclomatic_complexity'] = sum(cc_scores) / len(cc_scores) if cc_scores else 0
        mi_scores = mi_visit(code_str, multi=True)
        if isinstance(mi_scores, list) and mi_scores:
            # Assume mi_scores is list of (filename, score) tuples
            metrics['readability_score'] = mi_scores[0][1] if len(mi_scores[0]) > 1 else mi_scores[0][0]
        elif isinstance(mi_scores, (int, float)):
            metrics['readability_score'] = mi_scores
        else:
            metrics['readability_score'] = 0
    except Exception as e:
        print(f"Error computing radon metrics: {str(e)}")  # Debug: Log the exception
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
    
    Args:
        model_name (str): Name of the model to run.
        df (pd.DataFrame): The dataframe containing code samples.
        reasoning_level (str, optional): The reasoning level (default: "low").
    
        Returns:
        tuple[int, int]: Total matches and total tests across all frameworks.
    """
    # Core evaluation loop per (model, reasoning_level):
    # For each kernel problem:
    #   1. Determine expected input signature category
    #   2. Run baseline PyTorch code to obtain canonical outputs + perf metrics
    #   3. For each target framework:
    #       a. Translate code
    #       b. Collect code quality metrics
    #       c. Execute tests, compare outputs to baseline
    #       d. Aggregate pass/fail + resource delta metrics
    #       e. Append structured row to global results
    # WARNING: Changing start_index or end_index will change the number of samples processed
    #          and thus the total number of tests run and matches, incurring more costs.
    start_index, end_index = 0, 10
    global result_id
    code_samples = df.iloc[start_index:end_index, 0].tolist()  
    problem_ids = df.iloc[start_index:end_index, 0].tolist()
    model = get_model(model_name)
    total_matches = 0
    total_tests = 0
    # Sets map problem IDs to expected forward argument cardinality.
    samples_2_matrices = {1,2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,18,93,94,95,96,98,100}
    samples_3_matrices = {97, 99}
    samples_matrix_with_float = {5}
    for i, code in enumerate(code_samples):
        sample_num = problem_ids[i]
        # Categorize test shape to retrieve appropriate input factories across frameworks.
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
        baseline_map = {}
        baseline_times = []
        baseline_memories = []
        baseline_computes = []
        baseline_outputs_list = []
        # Execute baseline once per test input to establish authoritative outputs and perf averages.
        for test in tests_pytorch:
            inputs = test["inputs"]
            baseline_output, baseline_time, baseline_memory, baseline_compute = run_code(code, inputs)
            baseline_map[tuple(inputs)] = baseline_output
            baseline_times.append(baseline_time)
            baseline_memories.append(baseline_memory)
            baseline_computes.append(baseline_compute)
            if not isinstance(baseline_output, str):
                baseline_outputs_list.append(baseline_output)  # Only keep successful outputs.
        
        # Translate and evaluate for every non-PyTorch framework.
        for target_framework in Framework:
            if target_framework != Framework.JAX:
                continue  # Skip baseline.
            # Generate code for the target framework
            translated_code, api_metadata = generate_code(model, code, target_framework, reasoning_level)
            
            # Compute metrics
            metrics_gen = compute_metrics(translated_code, code)
            
            # Get tests for the target framework
            target_func_name = f"get_standard_{target_framework.value}_tests_{type_str}"
            tests_target = get_tests(target_framework, target_func_name)
            
            matches = 0
            total = len(tests_target)
            gen_times = []
            gen_memories = []
            gen_computes = []
            gen_outputs_list = []
            pass_count = 0
            fail_counts = {}
            for j, test in enumerate(tests_target):
                inputs = test["inputs"]
                target_output, gen_time, gen_memory, gen_compute = run_code(translated_code, inputs)
                gen_times.append(gen_time)
                gen_memories.append(gen_memory)
                gen_computes.append(gen_compute)
                expected = baseline_map.get(tuple(tests_pytorch[j]["inputs"]))
                # Error path: treat any exception message string as failure and categorize.
                if isinstance(target_output, str):
                    # Error occurred
                    category = categorize_error(target_output)
                    status = f"FAIL ({category})"
                    passed = False
                else:
                    # Compare numerically; shape + tolerance mismatches reported distinctly.
                    passed, category = compare_outputs(expected, target_output)
                    if passed:
                        status = "PASS"
                        # Collect for statistical similarity
                        gen_outputs_list.append(target_output)
                    else:
                        status = f"FAIL ({category})"
                
                # Update counters + categorized failure tallies.
                if passed:
                    matches += 1
                    pass_count += 1
                else:
                    fail_counts[category] = fail_counts.get(category, 0) + 1
                print(f"Model {model_name}, Reasoning {reasoning_level}, Framework {target_framework.value}, Sample {sample_num}, Test {j + 1}: {status}")
            
            # Compute average resource utilization deltas (generated - baseline).
            # Negative values indicate improvement vs baseline.
            avg_baseline_time = sum(baseline_times) / len(baseline_times) if baseline_times else 0
            avg_gen_time = sum(gen_times) / len(gen_times) if gen_times else 0
            avg_baseline_memory = sum(baseline_memories) / len(baseline_memories) if baseline_memories else 0
            avg_gen_memory = sum(gen_memories) / len(gen_memories) if gen_memories else 0
            avg_baseline_compute = sum(baseline_computes) / len(baseline_computes) if baseline_computes else 0
            avg_gen_compute = sum(gen_computes) / len(gen_computes) if gen_computes else 0
            metric_diffs = {
                # Directly store deltas + structural metrics for downstream analysis.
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
            
            # Print metric differences
            diff_str = ", ".join(f"{k}: {v:.3f}" if isinstance(v, (int, float)) else f"{k}: {v}" for k, v in metric_diffs.items())
            print(f"Model {model_name}, Reasoning {reasoning_level}, Sample {sample_num}, Framework {target_framework.value} Metrics Diffs: {diff_str}")
            
            if total > 0:
                sample_percentage = (matches / total) * 100
                print(f"Model {model_name}, Reasoning {reasoning_level}, Sample {sample_num}, Framework {target_framework.value}: {sample_percentage:.2f}% ({matches}/{total} tests matched)")
            
            test_results = {"PASS": pass_count, "FAIL": fail_counts}
            
            # Append a normalized row for later CSV emission.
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
                'prompt': api_metadata['prompt'],
                'generated_code': api_metadata['generated_code'],
                'api_reasoning_level': api_metadata['api_reasoning_level'],
                'generation_time': api_metadata['generation_time'],
                'prompt_tokens': api_metadata['prompt_tokens'],
                'completion_tokens': api_metadata['completion_tokens'],
                'total_tokens': api_metadata['total_tokens'],
            })
    
    return total_matches, total_tests  # Placeholder values (not updated inside loop).

def get_tests(framework: Framework, func_name: str) -> List[Dict[str, Any]]:
    """
    Retrieve standard test cases for a given framework and function name.
    
    Args:
        framework (Framework): The ML framework enum.
        func_name (str): The name of the function to call for tests.
    
    Returns:
        List[Dict[str, Any]]: List of test case dictionaries, each containing inputs and expected outputs.
    """
    # Indirection that allows each framework module to expose families of test generators
    # named consistently (e.g., get_standard_<framework>_tests_<category>).
    # Missing function gracefully returns empty list to avoid hard failures.
    module = FRAMEWORK_FUNCTIONS.get(framework)
    if not module:
        return []
    func = getattr(module, func_name, None)
    return func() if func else []