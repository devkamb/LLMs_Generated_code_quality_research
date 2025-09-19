from enum import Enum
from typing import Any, Dict, List
import pandas as pd
from ai_models import MODEL_REGISTRY, get_model
import tempfile
import importlib.util
import os
import jax.numpy as jnp
import sample_tests_sklearn
import sample_tests_tensorflow
import sample_tests_jax
import sample_tests_pytorch
import time
from difflib import SequenceMatcher
import tracemalloc
import numpy as np
import psutil
from radon.complexity import cc_visit
from radon.metrics import mi_visit
from scipy.stats import entropy, wasserstein_distance
import csv
import json
from google.cloud import storage

results = []
result_id = 0

class Framework(Enum):
    PYTORCH = "pytorch"
    JAX = "jax"
    SKLEARN = "sklearn"
    TENSORFLOW = "tensorflow"

FRAMEWORK_FUNCTIONS = {
    Framework.PYTORCH: sample_tests_pytorch,
    Framework.JAX: sample_tests_jax,
    Framework.TENSORFLOW: sample_tests_tensorflow,
    Framework.SKLEARN: sample_tests_sklearn,
}

def initialize_dataframe():
    splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    # sort the rows in the dataframe by the problem_id column
    df = df.sort_values(by="problem_id")
    return df

def run_all_models():
    # Initialize GCS client for testing upload
    client = storage.Client()
    bucket_name = 'model_sample_reasoning_framework_runs'
    bucket = client.bucket(bucket_name)
    
    # Create dummy CSV for testing
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as csvfile:
        fieldnames = ['id', 'model_name', 'reasoning_level', 'ml_framework', 'sample_num', 'test_results']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({'id': 1, 'model_name': 'test_model', 'reasoning_level': 'low', 'ml_framework': 'pytorch', 'sample_num': 1, 'test_results': 'PASS'})
        temp_csv_path = csvfile.name
    
    # Upload dummy CSV to GCS
    blob = bucket.blob('dummy_results.csv')
    try:
        blob.upload_from_filename(temp_csv_path)
        print(f"Dummy CSV uploaded to gs://{bucket_name}/dummy_results.csv for testing")
    except Exception as e:
        print(f"Failed to upload dummy CSV to GCS: {e}")
    finally:
        os.unlink(temp_csv_path)
    
    # Terminate early for testing
    return
    
    global result_id
    df = initialize_dataframe()
    reasoning_levels = ["minimal", "low", "medium", "high"]
    for model_name in MODEL_REGISTRY.keys():
        if model_name == "openai-o1" or model_name == "openai-o3" or model_name == "openai-o4-mini":
            reasoning_levels = reasoning_levels[1:]  
        for reasoning in reasoning_levels:
            total_matches, total_tests = run_model(model_name, df, reasoning)
            if total_tests > 0:
                percentage = (total_matches / total_tests) * 100
                print(f"Model {model_name}, Reasoning {reasoning} overall score: {percentage:.2f}% ({total_matches}/{total_tests} tests passed)")
            else:
                print(f"Model {model_name}, Reasoning {reasoning} overall score: No tests run")
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as csvfile:
        fieldnames = ['id', 'model_name', 'reasoning_level', 'ml_framework', 'sample_num', 'test_results', 'original_loc', 'loc_difference', 'num_forward_inputs', 'levenshtein_similarity', 'avg_runtime', 'avg_memory_usage', 'avg_compute_utilization', 'cyclomatic_complexity', 'readability_score', 'duplication_redundancy', 'statistical_similarity_kl', 'statistical_similarity_wasserstein']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
        temp_csv_path = csvfile.name
    
    # Upload to GCS
    client = storage.Client()
    bucket_name = 'model_sample_reasoning_framework_runs'  
    bucket = client.bucket(bucket_name)
    blob = bucket.blob('results.csv') 
    try:
        blob.upload_from_filename(temp_csv_path)
        print(f"CSV uploaded to gs://{bucket_name}/results.csv")
    except Exception as e:
        print(f"Failed to upload CSV to GCS: {e}")
    finally:
        os.unlink(temp_csv_path)

def run_code(code: str, inputs: List[Any]) -> tuple[Any, float, float, float]:
    """Execute code and return result, execution_time, peak_memory, compute_utilization."""
    tracemalloc.start()
    start_time = time.time()
    cpu_start = psutil.cpu_percent(interval=None)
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
    """Generate code for the target framework from PyTorch code using the model."""
    prompt = f"Given this PyTorch code, generate equivalent {target_framework.value} code that defines a class named 'Model' with a 'forward' method, matching the structure and functionality of the PyTorch code. Only generate the {target_framework.value} code and nothing else. The PyTorch code will be delimited by 3 '+' signs to indicate the start and end of the code block. +++{pytorch_code}+++"
    return model.generate(prompt, reasoning_level=reasoning_level)

def categorize_error(error_str: str) -> str:
    """Categorize the error based on the error string."""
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
    """Compare expected (PyTorch) and actual (target framework) outputs, returning pass status and category."""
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
            return False, "Bug: Shape Mismatch"
        if not jnp.allclose(expected_np, actual_np, atol=1e-6):
            return False, "Bug: Value Mismatch"
        return True, None
    except Exception as e:
        return False, f"Bug: Comparison Error ({str(e)})"

def compute_metrics(code_str: str, original_code: str = None) -> Dict[str, float]:
    """Compute metrics for the code string."""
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
    Run the specified model on the given dataframe for all target frameworks.
    """
    global result_id
    code_samples = df.iloc[:1, 0].tolist()
    problem_ids = df.iloc[:1]['problem_id'].tolist()
    model = get_model(model_name)
    total_matches = 0
    total_tests = 0
    samples_2_matrices = {1,2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,18,93,94,95,96,98,100}
    samples_3_matrices = {97, 99}
    samples_matrix_with_float = {5}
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
        baseline_map = {}
        baseline_times = []
        baseline_memories = []
        baseline_computes = []
        baseline_outputs_list = []
        for test in tests_pytorch:
            inputs = test["inputs"]
            baseline_output, baseline_time, baseline_memory, baseline_compute = run_code(code, inputs)
            baseline_map[tuple(inputs)] = baseline_output
            baseline_times.append(baseline_time)
            baseline_memories.append(baseline_memory)
            baseline_computes.append(baseline_compute)
            if not isinstance(baseline_output, str):
                baseline_outputs_list.append(baseline_output)
        
        # Loop over all target frameworks (excluding PyTorch)
        for target_framework in Framework:
            if target_framework == Framework.PYTORCH:
                continue
            
            # Generate code for the target framework
            translated_code = generate_code(model, code, target_framework, reasoning_level)
            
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
            kl_divs = []
            wassersteins = []
            pass_count = 0
            fail_counts = {}
            for j, test in enumerate(tests_target):
                inputs = test["inputs"]
                target_output, gen_time, gen_memory, gen_compute = run_code(translated_code, inputs)
                gen_times.append(gen_time)
                gen_memories.append(gen_memory)
                gen_computes.append(gen_compute)
                expected = baseline_map.get(tuple(tests_pytorch[j]["inputs"]))
                if isinstance(target_output, str):
                    # Error occurred
                    category = categorize_error(target_output)
                    status = f"FAIL ({category})"
                    passed = False
                else:
                    passed, category = compare_outputs(expected, target_output)
                    if passed:
                        status = "PASS"
                        # Collect for statistical similarity
                        gen_outputs_list.append(target_output)
                        if not isinstance(expected, str):
                            try:
                                exp_flat = np.array(expected).flatten()
                                gen_flat = np.array(target_output).flatten()
                                hist_exp, _ = np.histogram(exp_flat, bins=50, density=True)
                                hist_gen, _ = np.histogram(gen_flat, bins=50, density=True)
                                hist_exp += 1e-10  # Avoid zero
                                hist_gen += 1e-10
                                kl_divs.append(entropy(hist_exp, hist_gen))
                                # Use raw flattened arrays for Wasserstein distance (no normalization)
                                wassersteins.append(wasserstein_distance(exp_flat, gen_flat))
                            except:
                                pass
                if passed:
                    matches += 1
                    pass_count += 1
                else:
                    fail_counts[category] = fail_counts.get(category, 0) + 1
                print(f"Model {model_name}, Reasoning {reasoning_level}, Framework {target_framework.value}, Sample {sample_num}, Test {j + 1}: {status}")
            
            avg_baseline_time = sum(baseline_times) / len(baseline_times) if baseline_times else 0
            avg_gen_time = sum(gen_times) / len(gen_times) if gen_times else 0
            avg_baseline_memory = sum(baseline_memories) / len(baseline_memories) if baseline_memories else 0
            avg_gen_memory = sum(gen_memories) / len(gen_memories) if gen_memories else 0
            avg_baseline_compute = sum(baseline_computes) / len(baseline_computes) if baseline_computes else 0
            avg_gen_compute = sum(gen_computes) / len(gen_computes) if gen_computes else 0
            avg_kl = sum(kl_divs) / len(kl_divs) if kl_divs else 0
            avg_wasserstein = sum(wassersteins) / len(wassersteins) if wassersteins else 0
            
            metric_diffs = {
                'levenshtein_similarity': metrics_gen['levenshtein_similarity'],
                'avg_runtime': avg_gen_time - avg_baseline_time,
                'avg_memory_usage': avg_gen_memory - avg_baseline_memory,
                'avg_compute_utilization': avg_gen_compute - avg_baseline_compute,
                'loc_diff': metrics_gen['loc_diff'],
                'cyclomatic_complexity': metrics_gen['cyclomatic_complexity'],
                'readability_score': metrics_gen['readability_score'],
                'duplication_redundancy': metrics_gen['duplication_redundancy'],
                'statistical_similarity_kl': avg_kl,
                'statistical_similarity_wasserstein': avg_wasserstein,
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
                'statistical_similarity_kl': avg_kl,
                'statistical_similarity_wasserstein': avg_wasserstein
            })
    
    return total_matches, total_tests

def get_tests(framework: Framework, func_name: str) -> List[Dict[str, Any]]:
    """
    Returns a list of standard test cases for the given framework.
    """
    module = FRAMEWORK_FUNCTIONS.get(framework)
    if not module:
        return []
    func = getattr(module, func_name, None)
    return func() if func else []