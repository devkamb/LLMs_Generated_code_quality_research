import torch
import jax.numpy as jnp
import numpy as np
from typing import List, Dict, Any, Tuple
from enum import Enum
import re
import ast

class Framework(Enum):
    PYTORCH = "pytorch"
    JAX = "jax"
    NUMPY = "numpy"

class CodeAnalyzer:
    """Analyzes code to extract input requirements and generate test cases."""
    
    @staticmethod
    def extract_main_function(code: str) -> Tuple[str, List[str], List[Tuple]]:
        """Extract the main function name, parameters, and inferred shapes from any Python code."""
        try:
            tree = ast.parse(code)
            functions = []
            
            # Find all function definitions
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    functions.append(node)
            
            # Prioritize functions that look like entry points (e.g., no 'self', or named 'main')
            for func in functions:
                if func.name == 'main' or not any(arg.arg == 'self' for arg in func.args.args):
                    params = [arg.arg for arg in func.args.args if arg.arg != 'self']
                    shapes = CodeAnalyzer._infer_shapes_from_function(func, code)
                    return func.name, params, shapes
            
            # Fallback to first function
            if functions:
                func = functions[0]
                params = [arg.arg for arg in func.args.args if arg.arg != 'self']
                shapes = CodeAnalyzer._infer_shapes_from_function(func, code)
                return func.name, params, shapes
            
            return None, [], []
        except:
            return None, [], []
    
    @staticmethod
    def _infer_shapes_from_function(func: ast.FunctionDef, code: str) -> List[Tuple]:
        """Infer input shapes from function body and docstring."""
        shapes = []
        docstring = ast.get_docstring(func) or ""
        
        # Look for tensor/array creation patterns in the function body
        body_code = code[func.body[0].lineno-1:func.body[-1].end_lineno] if func.body else ""
        
        # Find patterns like rand, zeros, ones, etc.
        tensor_patterns = re.findall(r'(?:torch\.|jnp\.|np\.)(rand|zeros|ones|eye)\(([^)]+)\)', body_code)
        
        for _, args in tensor_patterns:
            try:
                dims = args.split(',')
                shape = tuple(min(4, int(d.strip()) if d.strip().isdigit() else 3) for d in dims)
                shapes.append(shape)
            except:
                shapes.append((2, 2))
        
        # If no patterns found, use docstring or default
        if not shapes:
            for param in func.args.args:
                if param.arg != 'self':
                    pattern = rf"{param.arg}.*?shape.*?\(([^)]+)\)"
                    match = re.search(pattern, docstring, re.IGNORECASE)
                    if match:
                        shape_str = match.group(1)
                        shape_parts = [part.strip() for part in shape_str.split(',')]
                        shape = tuple(CodeAnalyzer._convert_dim_to_size(part) for part in shape_parts)
                        shapes.append(shape)
                    else:
                        shapes.append((2, 2))
        
        return shapes
    
    @staticmethod
    def _convert_dim_to_size(dim_str: str) -> int:
        """Convert dimension string to small test size."""
        dim_str = dim_str.strip()
        if dim_str.isdigit():
            return min(int(dim_str), 4)  # Cap at 4 for efficiency
        elif 'batch' in dim_str.lower():
            return 2
        else:
            return 3  # Default small size
    
    @staticmethod
    def _extract_from_get_inputs(code: str) -> Tuple[List[str], List[Tuple]]:
        """Extract input info from get_inputs function."""
        try:
            # Find tensor creation patterns
            tensor_patterns = re.findall(r'torch\.rand\(([^)]+)\)', code)
            shapes = []
            for pattern in tensor_patterns:
                dims = pattern.split(',')
                # Convert to small sizes for testing
                shape = tuple(min(4, max(2, len(dims))) if not d.strip().isdigit() 
                             else min(4, int(d.strip())) for d in dims)
                shapes.append(shape)
            
            # Assume parameters are A, B, etc. based on number of tensors
            params = [chr(65 + i) for i in range(len(shapes))]  # A, B, C, ...
            return params, shapes
        except:
            return ['A', 'B'], [(2, 2), (2, 2)]

class DynamicTestGenerator:
    """Generates test cases dynamically based on code analysis."""
    
    @staticmethod
    def generate_test_cases(code: str, framework: Framework, num_tests: int = 3) -> List[Dict[str, Any]]:
        """Generate test cases for the given code and framework."""
        func_name, params, shapes = CodeAnalyzer.extract_main_function(code)
        
        if not func_name or not params:
            # Fallback for unstructured code
            return DynamicTestGenerator._generate_default_tests(framework, num_tests)
        
        test_cases = []
        for i in range(num_tests):
            inputs = []
            for shape in shapes:
                if isinstance(shape, (int, float)):
                    inputs.append(shape)
                else:
                    tensor = DynamicTestGenerator._create_tensor(shape, framework, test_variant=i)
                    inputs.append(tensor)
            
            test_cases.append({"inputs": inputs, "function_name": func_name})
        
        return test_cases
    
    @staticmethod
    def _create_tensor(shape: Tuple, framework: Framework, test_variant: int = 0):
        """Create a tensor with specific properties for testing."""
        if test_variant == 0:
            # Standard random tensor
            if framework == Framework.PYTORCH:
                return torch.randn(*shape)
            elif framework == Framework.JAX:
                return jnp.array(np.random.randn(*shape), dtype=jnp.float32)
        elif test_variant == 1:
            # Identity-like tensor (for square matrices)
            if len(shape) == 2 and shape[0] == shape[1]:
                if framework == Framework.PYTORCH:
                    return torch.eye(shape[0])
                elif framework == Framework.JAX:
                    return jnp.eye(shape[0], dtype=jnp.float32)
            else:
                # Ones tensor
                if framework == Framework.PYTORCH:
                    return torch.ones(*shape)
                elif framework == Framework.JAX:
                    return jnp.ones(shape, dtype=jnp.float32)
        else:
            # Edge case: zeros or small values
            if framework == Framework.PYTORCH:
                return torch.zeros(*shape) + 0.1
            elif framework == Framework.JAX:
                return jnp.zeros(shape, dtype=jnp.float32) + 0.1
    
    @staticmethod
    def _generate_default_tests(framework: Framework, num_tests: int) -> List[Dict[str, Any]]:
        """Generate default test cases when code analysis fails."""
        test_cases = []
        for i in range(num_tests):
            if framework == Framework.PYTORCH:
                A = torch.randn(2, 2)
                B = torch.randn(2, 2)
            else:  # JAX
                A = jnp.array(np.random.randn(2, 2), dtype=jnp.float32)
                B = jnp.array(np.random.randn(2, 2), dtype=jnp.float32)
            
            test_cases.append({"inputs": [A, B]})
        return test_cases

def get_dynamic_tests(code: str, framework: Framework, num_tests: int = 3) -> List[Dict[str, Any]]:
    """Main function to get dynamic test cases for any code and framework."""
    return DynamicTestGenerator.generate_test_cases(code, framework, num_tests)
