"""
Module for generating standard test cases for PyTorch-based functions.

This module provides functions to create test inputs for various PyTorch operations,
covering different tensor sizes, types, and edge cases to ensure robust testing.
"""

import torch
from typing import List, Dict, Any

def get_standard_pytorch_tests_2_matrices() -> List[Dict[str, Any]]:
    """
    Returns a standard set of 10 PyTorch test cases for functions with two torch.Tensor inputs.
    
    Each test case includes a dictionary with 'inputs' key containing two PyTorch tensors
    representing various matrix scenarios like small, identity, zero, negative, large,
    small, deterministic, singleton, upper triangular, and diagonal matrices.
    
    Returns:
        List[Dict[str, Any]]: List of test case dictionaries.
    """
    tests = []

    # Test 1: Small 2x2 matrices with known values
    A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    B = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    tests.append({"inputs": [A, B]})

    # Test 2: Identity matrices (3x3)
    A = torch.eye(3)
    B = torch.eye(3)
    tests.append({"inputs": [A, B]})

    # Test 3: Zero matrices (4x4)
    A = torch.zeros(4, 4)
    B = torch.zeros(4, 4)
    tests.append({"inputs": [A, B]})

    # Test 4: Negative values (2x2)
    A = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    B = torch.tensor([[-5.0, -6.0], [-7.0, -8.0]])
    tests.append({"inputs": [A, B]})

    # Test 5: Large values (2x2)
    A = torch.tensor([[1e10, 2e10], [3e10, 4e10]])
    B = torch.tensor([[5e10, 6e10], [7e10, 8e10]])
    tests.append({"inputs": [A, B]})

    # Test 6: Small float values (2x2)
    A = torch.tensor([[1e-10, 2e-10], [3e-10, 4e-10]])
    B = torch.tensor([[5e-10, 6e-10], [7e-10, 8e-10]])
    tests.append({"inputs": [A, B]})

    # Test 7: Deterministic 5x5 matrices
    A = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0, 9.0, 10.0],
                      [11.0, 12.0, 13.0, 14.0, 15.0],
                      [16.0, 17.0, 18.0, 19.0, 20.0],
                      [21.0, 22.0, 23.0, 24.0, 25.0]])
    B = torch.tensor([[26.0, 27.0, 28.0, 29.0, 30.0],
                      [31.0, 32.0, 33.0, 34.0, 35.0],
                      [36.0, 37.0, 38.0, 39.0, 40.0],
                      [41.0, 42.0, 43.0, 44.0, 45.0],
                      [46.0, 47.0, 48.0, 49.0, 50.0]])
    tests.append({"inputs": [A, B]})

    # Test 8: Singleton 1x1
    A = torch.tensor([[42.0]])
    B = torch.tensor([[2.0]])
    tests.append({"inputs": [A, B]})

    # Test 9: Upper triangular (3x3)
    A = torch.triu(torch.tensor([[1.0, 2.0, 3.0],
                                 [4.0, 5.0, 6.0],
                                 [7.0, 8.0, 9.0]]))
    B = torch.triu(torch.tensor([[9.0, 8.0, 7.0],
                                 [6.0, 5.0, 4.0],
                                 [3.0, 2.0, 1.0]]))
    tests.append({"inputs": [A, B]})

    # Test 10: Diagonal matrices (3x3)
    A = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    B = torch.diag(torch.tensor([4.0, 5.0, 6.0]))
    tests.append({"inputs": [A, B]})

    return tests

def get_standard_pytorch_tests_1_matrix() -> List[Dict[str, Any]]:
    """
    Returns 10 test cases for functions with a single torch.Tensor input.
    
    Each test case includes a dictionary with 'inputs' key containing one PyTorch tensor
    representing various matrix scenarios like small, identity, zero, negative, large,
    small, deterministic, singleton, upper triangular, and diagonal matrices.
    
    Returns:
        List[Dict[str, Any]]: List of test case dictionaries.
    """
    tests = []

    # Test 1: Small 2x2 matrix
    A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    tests.append({"inputs": [A]})

    # Test 2: Identity 3x3
    A = torch.eye(3)
    tests.append({"inputs": [A]})

    # Test 3: Zero 4x4
    A = torch.zeros(4, 4)
    tests.append({"inputs": [A]})

    # Test 4: Negative 2x2
    A = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    tests.append({"inputs": [A]})

    # Test 5: Large values 2x2
    A = torch.tensor([[1e10, 2e10], [3e10, 4e10]])
    tests.append({"inputs": [A]})

    # Test 6: Small values 2x2
    A = torch.tensor([[1e-10, 2e-10], [3e-10, 4e-10]])
    tests.append({"inputs": [A]})

    # Test 7: Deterministic 5x5
    A = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0, 9.0, 10.0],
                      [11.0, 12.0, 13.0, 14.0, 15.0],
                      [16.0, 17.0, 18.0, 19.0, 20.0],
                      [21.0, 22.0, 23.0, 24.0, 25.0]])
    tests.append({"inputs": [A]})

    # Test 8: Singleton 1x1
    A = torch.tensor([[42.0]])
    tests.append({"inputs": [A]})

    # Test 9: Upper triangular 3x3
    A = torch.triu(torch.tensor([[1.0, 2.0, 3.0],
                                 [4.0, 5.0, 6.0],
                                 [7.0, 8.0, 9.0]]))
    tests.append({"inputs": [A]})

    # Test 10: Diagonal 3x3
    A = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    tests.append({"inputs": [A]})

    return tests

def get_standard_pytorch_tests_3_matrices() -> List[Dict[str, Any]]:
    """
    Returns 10 test cases for functions with three torch.Tensor inputs.
    
    Each test case includes a dictionary with 'inputs' key containing three PyTorch tensors
    representing various matrix scenarios like small, identity, zero, negative, large,
    small, deterministic, singleton, upper triangular, and diagonal matrices.
    
    Returns:
        List[Dict[str, Any]]: List of test case dictionaries.
    """
    tests = []

    # Test 1: Small 2x2 matrices
    A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    B = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    C = torch.tensor([[9.0, 10.0], [11.0, 12.0]])
    tests.append({"inputs": [A, B, C]})

    # Test 2: Identity 3x3
    A = torch.eye(3)
    B = torch.eye(3)
    C = torch.eye(3)
    tests.append({"inputs": [A, B, C]})

    # Test 3: Zero 4x4
    A = torch.zeros(4, 4)
    B = torch.zeros(4, 4)
    C = torch.zeros(4, 4)
    tests.append({"inputs": [A, B, C]})

    # Test 4: Negative 2x2
    A = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    B = torch.tensor([[-5.0, -6.0], [-7.0, -8.0]])
    C = torch.tensor([[-9.0, -10.0], [-11.0, -12.0]])
    tests.append({"inputs": [A, B, C]})

    # Test 5: Large values 2x2
    A = torch.tensor([[1e10, 2e10], [3e10, 4e10]])
    B = torch.tensor([[5e10, 6e10], [7e10, 8e10]])
    C = torch.tensor([[9e10, 10e10], [11e10, 12e10]])
    tests.append({"inputs": [A, B, C]})

    # Test 6: Small values 2x2
    A = torch.tensor([[1e-10, 2e-10], [3e-10, 4e-10]])
    B = torch.tensor([[5e-10, 6e-10], [7e-10, 8e-10]])
    C = torch.tensor([[9e-10, 10e-10], [11e-10, 12e-10]])
    tests.append({"inputs": [A, B, C]})

    # Test 7: Deterministic 5x5
    A = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0, 9.0, 10.0],
                      [11.0, 12.0, 13.0, 14.0, 15.0],
                      [16.0, 17.0, 18.0, 19.0, 20.0],
                      [21.0, 22.0, 23.0, 24.0, 25.0]])
    B = torch.tensor([[26.0, 27.0, 28.0, 29.0, 30.0],
                      [31.0, 32.0, 33.0, 34.0, 35.0],
                      [36.0, 37.0, 38.0, 39.0, 40.0],
                      [41.0, 42.0, 43.0, 44.0, 45.0],
                      [46.0, 47.0, 48.0, 49.0, 50.0]])
    C = torch.tensor([[51.0, 52.0, 53.0, 54.0, 55.0],
                      [56.0, 57.0, 58.0, 59.0, 60.0],
                      [61.0, 62.0, 63.0, 64.0, 65.0],
                      [66.0, 67.0, 68.0, 69.0, 70.0],
                      [71.0, 72.0, 73.0, 74.0, 75.0]])
    tests.append({"inputs": [A, B, C]})

    # Test 8: Singleton 1x1
    A = torch.tensor([[42.0]])
    B = torch.tensor([[2.0]])
    C = torch.tensor([[3.0]])
    tests.append({"inputs": [A, B, C]})

    # Test 9: Upper triangular 3x3
    A = torch.triu(torch.tensor([[1.0, 2.0, 3.0],
                                 [4.0, 5.0, 6.0],
                                 [7.0, 8.0, 9.0]]))
    B = torch.triu(torch.tensor([[9.0, 8.0, 7.0],
                                 [6.0, 5.0, 4.0],
                                 [3.0, 2.0, 1.0]]))
    C = torch.triu(torch.tensor([[10.0, 11.0, 12.0],
                                 [13.0, 14.0, 15.0],
                                 [16.0, 17.0, 18.0]]))
    tests.append({"inputs": [A, B, C]})

    # Test 10: Diagonal 3x3
    A = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    B = torch.diag(torch.tensor([4.0, 5.0, 6.0]))
    C = torch.diag(torch.tensor([7.0, 8.0, 9.0]))
    tests.append({"inputs": [A, B, C]})

    return tests

def get_standard_pytorch_tests_matrix_with_float() -> List[Dict[str, Any]]:
    """
    Returns 10 test cases for functions with one torch.Tensor and one float input.
    
    Each test case includes a dictionary with 'inputs' key containing one PyTorch tensor
    and one float representing various matrix scenarios like small, identity, zero, negative, large,
    small, deterministic, singleton, upper triangular, and diagonal matrices.
    
    Returns:
        List[Dict[str, Any]]: List of test case dictionaries.
    """
    tests = []

    # Test 1: Small 2x2 matrix and float
    A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    f = 1.5
    tests.append({"inputs": [A, f]})

    # Test 2: Identity 3x3 and float
    A = torch.eye(3)
    f = 2.0
    tests.append({"inputs": [A, f]})

    # Test 3: Zero 4x4 and float
    A = torch.zeros(4, 4)
    f = 0.0
    tests.append({"inputs": [A, f]})

    # Test 4: Negative 2x2 and float
    A = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    f = -1.5
    tests.append({"inputs": [A, f]})

    # Test 5: Large values 2x2 and float
    A = torch.tensor([[1e10, 2e10], [3e10, 4e10]])
    f = 1e5
    tests.append({"inputs": [A, f]})

    # Test 6: Small values 2x2 and float
    A = torch.tensor([[1e-10, 2e-10], [3e-10, 4e-10]])
    f = 1e-5
    tests.append({"inputs": [A, f]})

    # Test 7: Deterministic 5x5 and float
    A = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0, 9.0, 10.0],
                      [11.0, 12.0, 13.0, 14.0, 15.0],
                      [16.0, 17.0, 18.0, 19.0, 20.0],
                      [21.0, 22.0, 23.0, 24.0, 25.0]])
    f = 3.14
    tests.append({"inputs": [A, f]})

    # Test 8: Singleton 1x1 and float
    A = torch.tensor([[42.0]])
    f = 0.5
    tests.append({"inputs": [A, f]})

    # Test 9: Upper triangular 3x3 and float
    A = torch.triu(torch.tensor([[1.0, 2.0, 3.0],
                                 [4.0, 5.0, 6.0],
                                 [7.0, 8.0, 9.0]]))
    f = 2.5
    tests.append({"inputs": [A, f]})

    # Test 10: Diagonal 3x3 and float
    A = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    f = 1.0
    tests.append({"inputs": [A, f]})

    return tests
