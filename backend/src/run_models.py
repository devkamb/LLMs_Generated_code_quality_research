from typing import Any, List
import pandas as pd
from ai_models import MODEL_REGISTRY, get_model
import tempfile
import importlib.util
import os
import jax
import jax.numpy as jnp
import subprocess
import sys

def initialize_dataframe():
    splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    # sort the rows in the dataframe by the problem_id column
    df = df.sort_values(by="problem_id")
    return df

def run_all_models():
    df = initialize_dataframe()
    for i, model_name in enumerate(MODEL_REGISTRY.keys()):
        total_matches, total_tests = run_model(model_name, df, is_first_model=(i == 0))
        if total_tests > 0:
            percentage = (total_matches / total_tests) * 100
            print(f"Model {model_name} overall score: {percentage:.2f}% ({total_matches}/{total_tests} tests passed)")
        else:
            print(f"Model {model_name} overall score: No tests run")

def run_code(code: str) -> str:
    """Execute a self-contained python script and return its stdout."""
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name
        
        result = subprocess.run([sys.executable, temp_file], capture_output=True, text=True, timeout=10)
        os.unlink(temp_file)

        if result.returncode != 0:
            return f"Error running code: {result.stderr}"
        return result.stdout
    except Exception as e:
        if 'temp_file' in locals() and os.path.exists(temp_file):
            os.unlink(temp_file)
        return f"Error running code: {str(e)}"

def clean_code(code: str) -> str:
    """Removes markdown code block formatting if present."""
    code = code.strip()
    if code.startswith("```python"):
        code = code[len("```python"):].strip()
    elif code.startswith("```"):
        code = code[len("```"):].strip()
    
    if code.endswith("```"):
        code = code[:-len("```")].strip()
        
    return code

def generate_jax_code(model, pytorch_code: str) -> str:
    """Generate JAX code from PyTorch code using the model."""
    prompt = f"Given this PyTorch code, generate equivalent JAX code. Your response should only be the raw JAX code, with no explanations or markdown formatting. The PyTorch code will be delimited by 3 '+' signs to indicate the start and end of the code block. +++{pytorch_code}+++"
    return model.generate(prompt)

def generate_pytorch_test_code(model, pytorch_code: str) -> str:
    """Generate a PyTorch test script for the given PyTorch code."""
    prompt = f"""Given this PyTorch code snippet, generate a Python script that tests it. The script should be self-contained and runnable. It should instantiate the model, create some sample inputs, run the model, and print the output tensor. Your response should only be the raw Python code for the script, with no explanations or markdown formatting.

PyTorch code:
```python
{pytorch_code}
```"""
    return model.generate(prompt)

def generate_jax_test_code(model, jax_code: str) -> str:
    """Generate a JAX test script for the given JAX code."""
    prompt = f"""Given this JAX code snippet, generate a Python script that tests it. The script should be self-contained and runnable. It should instantiate the model, create some sample inputs (same as for a corresponding PyTorch model), run the model, and print the output array. Your response should only be the raw Python code for the script, with no explanations or markdown formatting.

JAX code:
```python
{jax_code}
```"""
    return model.generate(prompt)


def compare_outputs(expected: Any, actual: Any) -> bool:
    """Compare expected (PyTorch) and actual (JAX) outputs."""
    return expected.strip() == actual.strip()

def run_model(model_name: str, df: pd.DataFrame, is_first_model: bool = False):
    """
    Run the specified model on the given dataframe.
    """
    code_samples = df.iloc[:5, 0].tolist()
    model = get_model(model_name)
    total_matches = 0
    total_tests = 0
    for i, code in enumerate(code_samples):
        print(f"--- Processing Sample {i+1} for model {model_name} ---")
        
        should_print_code = is_first_model and i == 0

        if should_print_code:
            print("\nOriginal PyTorch Code:\n", code)

        # Generate JAX code
        jax_code = generate_jax_code(model, code)
        jax_code = clean_code(jax_code)
        if should_print_code:
            print("\nGenerated JAX Code:\n", jax_code)
        
        # Generate PyTorch test code
        pytorch_test_code = generate_pytorch_test_code(model, code)
        pytorch_test_code = clean_code(pytorch_test_code)
        if should_print_code:
            print("\nGenerated PyTorch Test Code:\n", pytorch_test_code)
        
        # Generate JAX test code
        jax_test_code = generate_jax_test_code(model, jax_code)
        jax_test_code = clean_code(jax_test_code)
        if should_print_code:
            print("\nGenerated JAX Test Code:\n", jax_test_code)

        # Run tests
        pytorch_output = run_code(pytorch_test_code)
        jax_output = run_code(jax_test_code)

        match = compare_outputs(pytorch_output, jax_output)
        
        if match:
            total_matches += 1
            print(f"Model {model_name}, Sample {i + 1}: Outputs matched.")
        else:
            print(f"Model {model_name}, Sample {i + 1}: Outputs did not match.")
            print("PyTorch output:\n", pytorch_output)
            print("JAX output:\n", jax_output)

        total_tests += 1
    
    return total_matches, total_tests



