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

def run_code(code: str, inputs: List[Any]) -> Any:
    """Execute code by writing to a temp file and importing as a module, handling PyTorch or JAX."""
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
        return result
    except Exception as e:
        if 'temp_file' in locals():
            os.unlink(temp_file)
        return f"Error running code: {str(e)}"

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
        for test in tests_pytorch:
            inputs = test["inputs"]
            baseline_output = run_code(code, inputs)
            baseline_map[tuple(inputs)] = baseline_output
        
        # Loop over all target frameworks (excluding PyTorch)
        for target_framework in Framework:
            if target_framework == Framework.PYTORCH:
                continue
            
            # Generate code for the target framework
            translated_code = generate_code(model, code, target_framework)
            
            # Get tests for the target framework
            tests_target = get_tests(target_framework)
            
            matches = 0
            total = len(tests_target)
            for j, test in enumerate(tests_target):
                inputs = test["inputs"]
                target_output = run_code(translated_code, inputs)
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