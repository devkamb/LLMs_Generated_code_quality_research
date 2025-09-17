from typing import Any, List
import pandas as pd
from ai_models import MODEL_REGISTRY, get_model
import tempfile
import importlib.util
import os
import jax
import jax.numpy as jnp
import torch
import numpy as np

def initialize_dataframe():
    splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    # sort the rows in the dataframe by the problem_id column
    df = df.sort_values(by="problem_id")
    return df

def run_all_models():
    df = initialize_dataframe()
    for model_name in MODEL_REGISTRY.keys():
        run_model(model_name, df)
        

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

def generate_jax_code(model, pytorch_code: str) -> str:
    """Generate JAX code from PyTorch code using the model."""
    prompt = f"Given this PyTorch code, generate equivalent JAX code including the full Model class with a forward method. Only generate the JAX code and nothing else. The PyTorch code will be delimited by 3 '+' signs to indicate the start and end of the code block. +++{pytorch_code}+++"
    return model.generate(prompt)

def generate_test_inputs() -> dict:
    """Generate sample test inputs for PyTorch and JAX with the same values."""
    base_values = [[1.0, 2.0, 3.0], [[1.0, 2.0], [3.0, 4.0]]]
    return {
        "pytorch": [torch.tensor(val) for val in base_values],
        "jax": [jnp.array(val) for val in base_values]
    }

def test_equivalence(pytorch_code: str, jax_code: str, inputs: dict) -> bool:
    """Test if PyTorch and JAX codes produce equivalent outputs for given inputs."""
    try:
        result_pytorch = run_code(pytorch_code, inputs["pytorch"])
        result_jax = run_code(jax_code, inputs["jax"])
        
        # Check for errors
        if isinstance(result_pytorch, str) and "Error" in result_pytorch:
            print(f"PyTorch error: {result_pytorch}")
            return False
        if isinstance(result_jax, str) and "Error" in result_jax:
            print(f"JAX error: {result_jax}")
            return False
        
        # Convert to numpy for comparison
        np_pytorch = np.array(result_pytorch)
        np_jax = np.array(result_jax)
        print("PyTorch output:", np_pytorch)
        print("JAX output:", np_jax)
        
        # Check numerical closeness
        return np.allclose(np_pytorch, np_jax, rtol=1e-5, atol=1e-8)
    except Exception as e:
        print(f"Error in equivalence test: {e}")
        return False

def run_model(model_name: str, df: pd.DataFrame):
    """
    Run the specified model on the given dataframe.
    """
    code_samples = df.iloc[:5, 0].tolist()
    model = get_model(model_name)
    inputs = generate_test_inputs()
    for i, pytorch_code in enumerate(code_samples):
        jax_code = generate_jax_code(model, pytorch_code)
        is_equivalent = test_equivalence(pytorch_code, jax_code, inputs)
        print(f"Model {model_name}, Sample {i}: Equivalent = {is_equivalent}")





