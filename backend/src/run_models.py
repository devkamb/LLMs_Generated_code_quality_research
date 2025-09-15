from typing import Any, List, Dict
import pandas as pd
from ai_models import MODEL_REGISTRY, get_model
from sample_tests import get_dynamic_tests, Framework
import tempfile
import importlib.util
import os
import jax
import jax.numpy as jnp
import numpy as np
import ast
import re

def initialize_dataframe():
    splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    # sort the rows in the dataframe by the problem_id column
    df = df.sort_values(by="problem_id")
    return df

def detect_framework(code: str) -> Framework:
    """Detect the framework used in the code by analyzing imports."""
    if "import torch" in code or "torch." in code:
        return Framework.PYTORCH
    elif "import jax" in code or "jax." in code:
        return Framework.JAX
    elif "import numpy" in code or "np." in code:
        return Framework.NUMPY
    else:
        return Framework.NUMPY  # Default to NumPy for generic Python

def generate_jax_code(model, source_code: str, source_framework: Framework) -> str:
    """Generate JAX code from any source framework code."""
    framework_names = {
        Framework.PYTORCH: "PyTorch",
        Framework.JAX: "JAX",
        Framework.NUMPY: "NumPy"
    }
    
    source_name = framework_names[source_framework]
    
    prompt = f"""Given this {source_name} code, generate equivalent JAX code that performs the same computation. 
Only generate the JAX code and nothing else. Ensure the generated code:
1. Has the same functionality
2. Uses appropriate JAX operations
3. Maintains the same input/output interface
4. Is syntactically correct
5. Handles all edge cases from the original code

The {source_name} code will be delimited by 3 '+' signs:
+++{source_code}+++"""
    
    return model.generate(prompt)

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

def run_code_safe(code: str, inputs: List[Any], function_name: str = None) -> Dict[str, Any]:
    """Execute code safely and return comprehensive results for any structure."""
    result = {
        "output": None,
        "error": None,
        "compilation_success": False,
        "runtime_success": False,
        "execution_time": 0
    }
    
    temp_file = None
    try:
        import time
        start_time = time.time()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name
        
        spec = importlib.util.spec_from_file_location("temp_module", temp_file)
        module = importlib.util.module_from_spec(spec)
        
        # Test compilation
        spec.loader.exec_module(module)
        result["compilation_success"] = True
        
        # Test execution - try multiple entry points
        if function_name and hasattr(module, function_name):
            output = getattr(module, function_name)(*inputs)
            result["output"] = output
            result["runtime_success"] = True
        elif hasattr(module, 'main'):
            output = module.main(*inputs)
            result["output"] = output
            result["runtime_success"] = True
        else:
            # Try to execute the module directly if it has top-level code
            # This is a fallback for scripts without functions
            result["error"] = "No main function or entry point found"
        
        result["execution_time"] = time.time() - start_time
        
    except SyntaxError as e:
        result["error"] = f"Syntax Error: {str(e)}"
    except ImportError as e:
        result["error"] = f"Import Error: {str(e)}"
    except Exception as e:
        result["error"] = f"Runtime Error: {str(e)}"
        if result["compilation_success"]:
            result["runtime_success"] = False
    finally:
        if temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)
    
    return result

def compare_outputs(expected: Any, actual: Any) -> bool:
    """Compare expected (PyTorch) and actual (JAX) outputs."""
    if isinstance(expected, str) or isinstance(actual, str):
        return False
    try:
        expected_np = expected.detach().numpy()
        return jnp.allclose(expected_np, actual, atol=1e-6)
    except:
        return False

def compare_outputs_comprehensive(expected: Any, actual: Any, tolerance: float = 1e-5) -> Dict[str, Any]:
    """Comprehensive output comparison."""
    comparison = {
        "exact_match": False,
        "shape_match": False,
        "type_match": False,
        "numerical_close": False,
        "error": None
    }
    
    try:
        if isinstance(expected, str) or isinstance(actual, str):
            comparison["error"] = "One or both outputs are error strings"
            return comparison
        
        # Convert to numpy for comparison
        if hasattr(expected, 'detach'):
            expected_np = expected.detach().cpu().numpy()
        elif hasattr(expected, '__array__'):
            expected_np = np.array(expected)
        else:
            expected_np = expected
        
        if hasattr(actual, '__array__'):
            actual_np = np.array(actual)
        else:
            actual_np = actual
        
        # Check shapes
        if hasattr(expected_np, 'shape') and hasattr(actual_np, 'shape'):
            comparison["shape_match"] = expected_np.shape == actual_np.shape
        
        # Check types
        comparison["type_match"] = type(expected_np) == type(actual_np)
        
        # Check numerical closeness
        if comparison["shape_match"]:
            comparison["numerical_close"] = np.allclose(expected_np, actual_np, atol=tolerance, rtol=tolerance)
            comparison["exact_match"] = np.array_equal(expected_np, actual_np)
        
    except Exception as e:
        comparison["error"] = f"Comparison error: {str(e)}"
    
    return comparison

@staticmethod
def _compute_similarity(a, b) -> float:
    """Compute semantic similarity between outputs (simplified heuristic)."""
    try:
        if hasattr(a, 'shape') and hasattr(b, 'shape') and a.shape == b.shape:
            # For arrays, use correlation coefficient
            a_flat = a.flatten()
            b_flat = b.flatten()
            if len(a_flat) > 1:
                corr = np.corrcoef(a_flat, b_flat)[0, 1]
                return max(0, corr) if not np.isnan(corr) else 0.0
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            # For scalars, check relative difference
            if a != 0:
                return 1.0 - min(1.0, abs((a - b) / a))
            else:
                return 1.0 if b == 0 else 0.0
    except:
        pass
    return 0.0

def compare_outputs_semantic(expected: Any, actual: Any) -> Dict[str, Any]:
    """Comprehensive output comparison with semantic matching."""
    comparison = {
        "exact_match": False,
        "shape_match": False,
        "type_match": False,
        "numerical_close": False,
        "semantic_similarity": 0.0,
        "error": None
    }
    
    try:
        if isinstance(expected, str) or isinstance(actual, str):
            comparison["error"] = "One or both outputs are error strings"
            return comparison
        
        # Convert to numpy for comparison
        if hasattr(expected, 'detach'):
            expected_np = expected.detach().cpu().numpy()
        elif hasattr(expected, '__array__'):
            expected_np = np.array(expected)
        else:
            expected_np = expected
        
        if hasattr(actual, '__array__'):
            actual_np = np.array(actual)
        else:
            actual_np = actual
        
        # Check shapes
        if hasattr(expected_np, 'shape') and hasattr(actual_np, 'shape'):
            comparison["shape_match"] = expected_np.shape == actual_np.shape
        
        # Check types
        comparison["type_match"] = type(expected_np) == type(actual_np)
        
        # Check numerical closeness
        if comparison["shape_match"]:
            comparison["numerical_close"] = np.allclose(expected_np, actual_np, atol=1e-5, rtol=1e-5)
            comparison["exact_match"] = np.array_equal(expected_np, actual_np)
        
        # Semantic similarity for non-numerical cases
        if not comparison["numerical_close"]:
            comparison["semantic_similarity"] = compare_outputs_semantic._compute_similarity(expected_np, actual_np)
        
    except Exception as e:
        comparison["error"] = f"Comparison error: {str(e)}"
    
    return comparison

def evaluate_translation_quality(source_results: List[Dict], target_results: List[Dict]) -> Dict[str, float]:
    """Evaluate the quality of code translation with semantic metrics."""
    if len(source_results) != len(target_results):
        return {"error": "Mismatched number of test results"}
    
    metrics = {
        "compilation_rate": 0,
        "runtime_success_rate": 0,
        "functional_equivalence_rate": 0,
        "exact_match_rate": 0,
        "shape_match_rate": 0,
        "semantic_similarity_avg": 0,
        "performance_ratio": 0
    }
    
    total_tests = len(target_results)
    if total_tests == 0:
        return metrics
    
    compilation_successes = 0
    runtime_successes = 0
    functional_matches = 0
    exact_matches = 0
    shape_matches = 0
    total_semantic_similarity = 0
    total_time_source = 0
    total_time_target = 0
    
    for source_result, target_result in zip(source_results, target_results):
        if target_result["compilation_success"]:
            compilation_successes += 1
        
        if target_result["runtime_success"]:
            runtime_successes += 1
        
        if source_result["runtime_success"] and target_result["runtime_success"]:
            comparison = compare_outputs_semantic(source_result["output"], target_result["output"])
            
            if comparison["numerical_close"] or comparison["semantic_similarity"] > 0.8:
                functional_matches += 1
            
            if comparison["exact_match"]:
                exact_matches += 1
                
            if comparison["shape_match"]:
                shape_matches += 1
            
            total_semantic_similarity += comparison["semantic_similarity"]
        
        total_time_source += source_result.get("execution_time", 0)
        total_time_target += target_result.get("execution_time", 0)
    
    metrics["compilation_rate"] = compilation_successes / total_tests
    metrics["runtime_success_rate"] = runtime_successes / total_tests
    metrics["functional_equivalence_rate"] = functional_matches / total_tests
    metrics["exact_match_rate"] = exact_matches / total_tests
    metrics["shape_match_rate"] = shape_matches / total_tests
    metrics["semantic_similarity_avg"] = total_semantic_similarity / total_tests if total_tests > 0 else 0
    
    if total_time_source > 0:
        metrics["performance_ratio"] = total_time_target / total_time_source
    
    return metrics

def run_model(model_name: str, df: pd.DataFrame):
    """Run the specified model on the given dataframe with generic dynamic testing."""
    code_samples = df.iloc[:5, 0].tolist()
    model = get_model(model_name)
    
    total_metrics = {
        "compilation_rate": 0,
        "runtime_success_rate": 0,
        "functional_equivalence_rate": 0,
        "exact_match_rate": 0,
        "shape_match_rate": 0,
        "semantic_similarity_avg": 0,
        "performance_ratio": 0
    }
    
    valid_samples = 0
    
    for i, code in enumerate(code_samples):
        print(f"\nProcessing Sample {i + 1}...")
        
        # Detect source framework
        source_framework = detect_framework(code)
        
        # Generate dynamic test cases for source framework
        source_tests = get_dynamic_tests(code, source_framework, num_tests=3)
        
        if not source_tests:
            print(f"  Could not generate tests for sample {i + 1}")
            continue
        
        # Run source code
        source_results = []
        for test in source_tests:
            function_name = test.get("function_name")
            result = run_code_safe(code, test["inputs"], function_name)
            source_results.append(result)
        
        # Generate JAX code
        generated_code = generate_jax_code(model, code, source_framework)
        
        # Generate equivalent test cases for JAX
        jax_tests = get_dynamic_tests(generated_code, Framework.JAX, num_tests=3)
        
        # Run generated JAX code
        target_results = []
        for test in jax_tests:
            function_name = test.get("function_name")
            result = run_code_safe(generated_code, test["inputs"], function_name)
            target_results.append(result)
        
        # Evaluate translation quality
        sample_metrics = evaluate_translation_quality(source_results, target_results)
        
        if "error" not in sample_metrics:
            valid_samples += 1
            for key in total_metrics:
                total_metrics[key] += sample_metrics[key]
            
            # Print sample results
            print(f"  Sample {i + 1} Results:")
            print(f"    Compilation Success: {sample_metrics['compilation_rate']:.2%}")
            print(f"    Runtime Success: {sample_metrics['runtime_success_rate']:.2%}")
            print(f"    Functional Equivalence: {sample_metrics['functional_equivalence_rate']:.2%}")
            print(f"    Exact Match: {sample_metrics['exact_match_rate']:.2%}")
            print(f"    Shape Match: {sample_metrics['shape_match_rate']:.2%}")
            print(f"    Semantic Similarity: {sample_metrics['semantic_similarity_avg']:.2f}")
        else:
            print(f"  Error in sample {i + 1}: {sample_metrics['error']}")
    
    # Calculate averages
    if valid_samples > 0:
        for key in total_metrics:
            total_metrics[key] /= valid_samples
    
    return total_metrics

def run_all_models():
    """Run all models and display comprehensive results."""
    df = initialize_dataframe()
    
    for model_name in MODEL_REGISTRY.keys():
        print(f"\n{'='*50}")
        print(f"Testing Model: {model_name}")
        print(f"{'='*50}")
        
        metrics = run_model(model_name, df)
        
        print(f"\nOverall Results for {model_name}:")
        print(f"  Compilation Success Rate: {metrics['compilation_rate']:.2%}")
        print(f"  Runtime Success Rate: {metrics['runtime_success_rate']:.2%}")
        print(f"  Functional Equivalence Rate: {metrics['functional_equivalence_rate']:.2%}")
        print(f"  Exact Match Rate: {metrics['exact_match_rate']:.2%}")
        print(f"  Shape Match Rate: {metrics['shape_match_rate']:.2%}")
        print(f"  Average Semantic Similarity: {metrics['semantic_similarity_avg']:.2f}")
        if metrics['performance_ratio'] > 0:
            print(f"  Performance Ratio (JAX/Source): {metrics['performance_ratio']:.2f}x")



