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
import ast
import time
import tokenize
from difflib import SequenceMatcher

class Framework(Enum):
    PYTORCH = "pytorch"
    JAX = "jax"
    SKLEARN = "sklearn"
    TENSORFLOW = "tensorflow"

FRAMEWORK_FUNCTIONS = {
    Framework.PYTORCH: (sample_tests_pytorch, "get_standard_pytorch_tests"),
    Framework.JAX: (sample_tests_jax, "get_standard_jax_tests"),
    Framework.TENSORFLOW: (sample_tests_tensorflow, "get_standard_tensorflow_tests"),
    Framework.SKLEARN: (sample_tests_sklearn, "get_standard_sklearn_tests"),
}

def initialize_dataframe():
    splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    # sort the rows in the dataframe by the problem_id column
    df = df.sort_values(by="problem_id")
    return df

def run_all_models():
    df = initialize_dataframe()
    for model_name in MODEL_REGISTRY.keys():
        total_matches, total_tests = run_model(model_name, df)
        if total_tests > 0:
            percentage = (total_matches / total_tests) * 100
            print(f"Model {model_name} overall score: {percentage:.2f}% ({total_matches}/{total_tests} tests passed)")
        else:
            print(f"Model {model_name} overall score: No tests run")

def run_code(code: str, inputs: List[Any]) -> tuple[Any, float]:
    """Execute code by writing to a temp file and importing as a module, handling PyTorch or JAX. Returns (result, execution_time)."""
    start_time = time.time()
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
        return result, execution_time
    except Exception as e:
        if 'temp_file' in locals():
            os.unlink(temp_file)
        execution_time = time.time() - start_time
        return f"Error running code: {str(e)}", execution_time

def generate_code(model, pytorch_code: str, target_framework: Framework) -> str:
    """Generate code for the target framework from PyTorch code using the model."""
    prompt = f"Given this PyTorch code, generate equivalent {target_framework.value} code that defines a class named 'Model' with a 'forward' method, matching the structure and functionality of the PyTorch code. Only generate the {target_framework.value} code and nothing else. The PyTorch code will be delimited by 3 '+' signs to indicate the start and end of the code block. +++{pytorch_code}+++"
    return model.generate(prompt)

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
    """Compute various metrics for the code string."""
    metrics = {}
    metrics['code_length'] = len(code_str)
    metrics['num_lines'] = code_str.count('\n') + 1
    try:
        tree = ast.parse(code_str)
        metrics['num_functions'] = len([node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)])
        metrics['num_classes'] = len([node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)])
        metrics['num_imports'] = len([node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))])
        metrics['num_loops'] = len([node for node in ast.walk(tree) if isinstance(node, (ast.For, ast.While))])
        metrics['num_conditionals'] = len([node for node in ast.walk(tree) if isinstance(node, ast.If)])
        metrics['ast_nodes'] = len(list(ast.walk(tree)))
    except:
        metrics['num_functions'] = 0
        metrics['num_classes'] = 0
        metrics['num_imports'] = 0
        metrics['num_loops'] = 0
        metrics['num_conditionals'] = 0
        metrics['ast_nodes'] = 0
    try:
        tokens = list(tokenize.generate_tokens(tokenize.StringIO(code_str).readline))
        metrics['token_count'] = len(tokens)
    except:
        metrics['token_count'] = 0
    if original_code:
        metrics['levenshtein_similarity'] = SequenceMatcher(None, code_str, original_code).ratio()
    else:
        metrics['levenshtein_similarity'] = 1.0  # For original code itself
    return metrics

def run_model(model_name: str, df: pd.DataFrame):
    """
    Run the specified model on the given dataframe for all target frameworks.
    """
    code_samples = df.iloc[:2, 0].tolist()
    model = get_model(model_name)
    total_matches = 0
    total_tests = 0
    for i, code in enumerate(code_samples):
        tests_pytorch = get_tests(Framework.PYTORCH)
        baseline_map = {}
        baseline_times = []
        for test in tests_pytorch:
            inputs = test["inputs"]
            baseline_output, baseline_time = run_code(code, inputs)
            baseline_map[tuple(inputs)] = baseline_output
            baseline_times.append(baseline_time)
        
        # Loop over all target frameworks (excluding PyTorch)
        for target_framework in Framework:
            if target_framework == Framework.PYTORCH:
                continue
            
            # Generate code for the target framework
            translated_code = generate_code(model, code, target_framework)
            
            # Compute metrics
            metrics_orig = compute_metrics(code)
            metrics_gen = compute_metrics(translated_code, code)
            metric_diffs = {k: metrics_gen[k] - metrics_orig[k] for k in metrics_orig if k != 'levenshtein_similarity'}
            metric_diffs['levenshtein_similarity'] = metrics_gen['levenshtein_similarity']  # Keep as is
            
            # Get tests for the target framework
            tests_target = get_tests(target_framework)
            
            matches = 0
            total = len(tests_target)
            gen_times = []
            for j, test in enumerate(tests_target):
                inputs = test["inputs"]
                target_output, gen_time = run_code(translated_code, inputs)
                gen_times.append(gen_time)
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
                    else:
                        status = f"FAIL ({category})"
                if passed:
                    matches += 1
                print(f"Model {model_name}, Framework {target_framework.value}, Sample {i + 1}, Test {j + 1}: {status}")
            
            avg_baseline_time = sum(baseline_times) / len(baseline_times) if baseline_times else 0
            avg_gen_time = sum(gen_times) / len(gen_times) if gen_times else 0
            metric_diffs['avg_runtime'] = avg_gen_time - avg_baseline_time
            
            # Print metric differences
            diff_str = ", ".join(f"{k}: {v:.3f}" for k, v in metric_diffs.items())
            print(f"Model {model_name}, Sample {i + 1}, Framework {target_framework.value} Metrics Diffs: {diff_str}")
            
            if total > 0:
                sample_percentage = (matches / total) * 100
                print(f"Model {model_name}, Sample {i + 1}, Framework {target_framework.value}: {sample_percentage:.2f}% ({matches}/{total} tests matched)")
            
            total_matches += matches
            total_tests += total
    
    return total_matches, total_tests

def get_tests(framework: Framework) -> List[Dict[str, Any]]:
    """
    Returns a list of standard test cases for the given framework.
    """
    module, func_name = FRAMEWORK_FUNCTIONS.get(framework, (None, None))
    if not module:
        return []

    func = getattr(module, func_name, None)
    return func() if func else []