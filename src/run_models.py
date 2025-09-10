from typing import Any, List
import pandas as pd
from ai_models import MODEL_REGISTRY, get_model
from sample_tests import get_tests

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

def run_pytorch_code(code: str, inputs: List[Any]) -> Any:
    """Execute PyTorch code with given inputs and return outputs."""
    try:
        local_vars = {}
        exec(code, {"torch": __import__("torch"), "torch.nn": __import__("torch.nn")}, local_vars)
        if 'Model' in local_vars:
            model = local_vars['Model']()
            return model.forward(*inputs)
        elif 'forward' in local_vars:
            return local_vars['forward'](*inputs)
        else:
            return "No 'Model' or 'forward' function found in the code"
    except Exception as e:
        return f"Error running PyTorch code: {str(e)}"

def run_model(model_name: str, df: pd.DataFrame):
    # grab the code from the first column of the dataset for the first 20 rows
    # change range to 20 
    code_samples = df.iloc[:1, 0].tolist()
    model = get_model(model_name)
    for i, code in enumerate(code_samples):
        print(f"Code Sample {i+1}:\n{code}\n")
        tests = get_tests(i + 1)  
        print(f"tests: {tests}")
        baseline_map = {}
        for test in tests:
            inputs = test["inputs"]
            print(f"inputs: {inputs}")
            baseline_output = run_pytorch_code(code, inputs)
            print(f"baseline_output: {baseline_output}")
            baseline_map[tuple(inputs)] = baseline_output  # Use tuple of tensors as key
        # Now baseline_map has inputs -> output for comparison
        # TODO: Generate JAX code, run with same inputs, compare to baseline_map
        print(f"baseline_map: {baseline_map}")
