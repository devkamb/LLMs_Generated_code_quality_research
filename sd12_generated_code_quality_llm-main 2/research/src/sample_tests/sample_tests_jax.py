"""
Module for generating standard test cases for JAX-based functions.

This module provides functions to create test inputs for various JAX operations,
covering different matrix sizes, types, and edge cases to ensure robust testing.
"""

import jax.numpy as jnp
from typing import List, Dict, Any

def get_standard_jax_tests_2_matrices() -> List[Dict[str, Any]]:
    """
    Returns 10 test cases for functions with two jnp.ndarray inputs.
    
    Each test case includes a dictionary with 'inputs' key containing two JAX arrays
    representing various matrix scenarios like small, identity, zero, negative, large,
    small, deterministic, singleton, upper triangular, and diagonal matrices.
    
    Returns:
        List[Dict[str, Any]]: List of test case dictionaries.
    """
    tests = []

    # 1. Small 2x2
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    B = jnp.array([[5.0, 6.0], [7.0, 8.0]])
    tests.append({"inputs": [A, B]})

    # 2. Identity 3x3
    A = jnp.eye(3)
    B = jnp.eye(3)
    tests.append({"inputs": [A, B]})

    # 3. Zero 4x4
    A = jnp.zeros((4, 4))
    B = jnp.zeros((4, 4))
    tests.append({"inputs": [A, B]})

    # 4. Negative 2x2
    A = jnp.array([[-1.0, -2.0], [-3.0, -4.0]])
    B = jnp.array([[-5.0, -6.0], [-7.0, -8.0]])
    tests.append({"inputs": [A, B]})

    # 5. Large values
    A = jnp.array([[1e10, 2e10], [3e10, 4e10]])
    B = jnp.array([[5e10, 6e10], [7e10, 8e10]])
    tests.append({"inputs": [A, B]})

    # 6. Small float values
    A = jnp.array([[1e-10, 2e-10], [3e-10, 4e-10]])
    B = jnp.array([[5e-10, 6e-10], [7e-10, 8e-10]])
    tests.append({"inputs": [A, B]})

    # 7. Deterministic 5x5 matrices
    A = jnp.array([[1.0, 2.0, 3.0, 4.0, 5.0],
                   [6.0, 7.0, 8.0, 9.0, 10.0],
                   [11.0, 12.0, 13.0, 14.0, 15.0],
                   [16.0, 17.0, 18.0, 19.0, 20.0],
                   [21.0, 22.0, 23.0, 24.0, 25.0]])
    B = jnp.array([[26.0, 27.0, 28.0, 29.0, 30.0],
                   [31.0, 32.0, 33.0, 34.0, 35.0],
                   [36.0, 37.0, 38.0, 39.0, 40.0],
                   [41.0, 42.0, 43.0, 44.0, 45.0],
                   [46.0, 47.0, 48.0, 49.0, 50.0]])
    tests.append({"inputs": [A, B]})

    # 8. Singleton 1x1
    A = jnp.array([[42.0]])
    B = jnp.array([[2.0]])
    tests.append({"inputs": [A, B]})

    # 9. Upper triangular
    A = jnp.triu(jnp.array([[1.0, 2.0, 3.0],
                             [4.0, 5.0, 6.0],
                             [7.0, 8.0, 9.0]]))
    B = jnp.triu(jnp.array([[9.0, 8.0, 7.0],
                             [6.0, 5.0, 4.0],
                             [3.0, 2.0, 1.0]]))
    tests.append({"inputs": [A, B]})

    # 10. Diagonal
    A = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
    B = jnp.diag(jnp.array([4.0, 5.0, 6.0]))
    tests.append({"inputs": [A, B]})

    return tests

def get_standard_jax_tests_1_matrix() -> List[Dict[str, Any]]:
    """
    Returns 10 test cases for functions with one jnp.ndarray and one float input.

    Each test case includes a dictionary with 'inputs' key containing one JAX array
    and one float representing various matrix scenarios like small, identity, zero, negative, large,
    small, deterministic, singleton, upper triangular, and diagonal matrices.

    Returns:
        List[Dict[str, Any]]: List of test case dictionaries.
    """
    tests = []

    # Test 1: Small 2x2 matrix
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    tests.append({"inputs": [A]})

    # Test 2: Identity 3x3
    A = jnp.eye(3)
    tests.append({"inputs": [A]})

    # Test 3: Zero 4x4
    A = jnp.zeros((4, 4))
    tests.append({"inputs": [A]})

    # Test 4: Negative 2x2
    A = jnp.array([[-1.0, -2.0], [-3.0, -4.0]])
    tests.append({"inputs": [A]})

    # Test 5: Large values 2x2
    A = jnp.array([[1e10, 2e10], [3e10, 4e10]])
    tests.append({"inputs": [A]})

    # Test 6: Small values 2x2
    A = jnp.array([[1e-10, 2e-10], [3e-10, 4e-10]])
    tests.append({"inputs": [A]})

    # Test 7: Deterministic 5x5
    A = jnp.array([[1.0, 2.0, 3.0, 4.0, 5.0],
                   [6.0, 7.0, 8.0, 9.0, 10.0],
                   [11.0, 12.0, 13.0, 14.0, 15.0],
                   [16.0, 17.0, 18.0, 19.0, 20.0],
                   [21.0, 22.0, 23.0, 24.0, 25.0]])
    tests.append({"inputs": [A]})

    # Test 8: Singleton 1x1
    A = jnp.array([[42.0]])
    tests.append({"inputs": [A]})

    # Test 9: Upper triangular 3x3
    A = jnp.triu(jnp.array([[1.0, 2.0, 3.0],
                             [4.0, 5.0, 6.0],
                             [7.0, 8.0, 9.0]]))
    tests.append({"inputs": [A]})

    # Test 10: Diagonal 3x3
    A = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
    tests.append({"inputs": [A]})

    return tests

def get_standard_jax_tests_3_matrices() -> List[Dict[str, Any]]:
    """
    Returns 10 test cases for functions with three jnp.ndarray inputs.

    Each test case includes a dictionary with 'inputs' key containing three JAX arrays
    representing various matrix scenarios like small, identity, zero, negative, large,
    small, deterministic, singleton, upper triangular, and diagonal matrices.

    Returns:
        List[Dict[str, Any]]: List of test case dictionaries.
    """
    tests = []

    # Test 1: Small 2x2 matrices
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    B = jnp.array([[5.0, 6.0], [7.0, 8.0]])
    C = jnp.array([[9.0, 10.0], [11.0, 12.0]])
    tests.append({"inputs": [A, B, C]})

    # Test 2: Identity 3x3
    A = jnp.eye(3)
    B = jnp.eye(3)
    C = jnp.eye(3)
    tests.append({"inputs": [A, B, C]})

    # Test 3: Zero 4x4
    A = jnp.zeros((4, 4))
    B = jnp.zeros((4, 4))
    C = jnp.zeros((4, 4))
    tests.append({"inputs": [A, B, C]})

    # Test 4: Negative 2x2
    A = jnp.array([[-1.0, -2.0], [-3.0, -4.0]])
    B = jnp.array([[-5.0, -6.0], [-7.0, -8.0]])
    C = jnp.array([[-9.0, -10.0], [-11.0, -12.0]])
    tests.append({"inputs": [A, B, C]})

    # Test 5: Large values 2x2
    A = jnp.array([[1e10, 2e10], [3e10, 4e10]])
    B = jnp.array([[5e10, 6e10], [7e10, 8e10]])
    C = jnp.array([[9e10, 10e10], [11e10, 12e10]])
    tests.append({"inputs": [A, B, C]})

    # Test 6: Small values 2x2
    A = jnp.array([[1e-10, 2e-10], [3e-10, 4e-10]])
    B = jnp.array([[5e-10, 6e-10], [7e-10, 8e-10]])
    C = jnp.array([[9e-10, 10e-10], [11e-10, 12e-10]])
    tests.append({"inputs": [A, B, C]})

    # Test 7: Deterministic 5x5
    A = jnp.array([[1.0, 2.0, 3.0, 4.0, 5.0],
                   [6.0, 7.0, 8.0, 9.0, 10.0],
                   [11.0, 12.0, 13.0, 14.0, 15.0],
                   [16.0, 17.0, 18.0, 19.0, 20.0],
                   [21.0, 22.0, 23.0, 24.0, 25.0]])
    B = jnp.array([[26.0, 27.0, 28.0, 29.0, 30.0],
                   [31.0, 32.0, 33.0, 34.0, 35.0],
                   [36.0, 37.0, 38.0, 39.0, 40.0],
                   [41.0, 42.0, 43.0, 44.0, 45.0],
                   [46.0, 47.0, 48.0, 49.0, 50.0]])
    C = jnp.array([[51.0, 52.0, 53.0, 54.0, 55.0],
                   [56.0, 57.0, 58.0, 59.0, 60.0],
                   [61.0, 62.0, 63.0, 64.0, 65.0],
                   [66.0, 67.0, 68.0, 69.0, 70.0],
                   [71.0, 72.0, 73.0, 74.0, 75.0]])
    tests.append({"inputs": [A, B, C]})

    # Test 8: Singleton 1x1
    A = jnp.array([[42.0]])
    B = jnp.array([[2.0]])
    C = jnp.array([[3.0]])
    tests.append({"inputs": [A, B, C]})

    # Test 9: Upper triangular 3x3
    A = jnp.triu(jnp.array([[1.0, 2.0, 3.0],
                             [4.0, 5.0, 6.0],
                             [7.0, 8.0, 9.0]]))
    B = jnp.triu(jnp.array([[9.0, 8.0, 7.0],
                             [6.0, 5.0, 4.0],
                             [3.0, 2.0, 1.0]]))
    C = jnp.triu(jnp.array([[10.0, 11.0, 12.0],
                             [13.0, 14.0, 15.0],
                             [16.0, 17.0, 18.0]]))
    tests.append({"inputs": [A, B, C]})

    # Test 10: Diagonal 3x3
    A = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
    B = jnp.diag(jnp.array([4.0, 5.0, 6.0]))
    C = jnp.diag(jnp.array([7.0, 8.0, 9.0]))
    tests.append({"inputs": [A, B, C]})

    return tests

def get_standard_jax_tests_matrix_with_float() -> List[Dict[str, Any]]:
    """
    Returns 10 test cases for functions with one jnp.ndarray and one float input.

    Each test case includes a dictionary with 'inputs' key containing one JAX array
    and one float representing various matrix scenarios like small, identity, zero, negative, large,
    small, deterministic, singleton, upper triangular, and diagonal matrices.

    Returns:
        List[Dict[str, Any]]: List of test case dictionaries.
    """
    tests = []

    # Test 1: Small 2x2 matrix and float
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    f = 1.5
    tests.append({"inputs": [A, f]})

    # Test 2: Identity 3x3 and float
    A = jnp.eye(3)
    f = 2.0
    tests.append({"inputs": [A, f]})

    # Test 3: Zero 4x4 and float
    A = jnp.zeros((4, 4))
    f = 0.0
    tests.append({"inputs": [A, f]})

    # Test 4: Negative 2x2 and float
    A = jnp.array([[-1.0, -2.0], [-3.0, -4.0]])
    f = -1.5
    tests.append({"inputs": [A, f]})

    # Test 5: Large values 2x2 and float
    A = jnp.array([[1e10, 2e10], [3e10, 4e10]])
    f = 1e5
    tests.append({"inputs": [A, f]})

    # Test 6: Small values 2x2 and float
    A = jnp.array([[1e-10, 2e-10], [3e-10, 4e-10]])
    f = 1e-5
    tests.append({"inputs": [A, f]})

    # Test 7: Deterministic 5x5 and float
    A = jnp.array([[1.0, 2.0, 3.0, 4.0, 5.0],
                   [6.0, 7.0, 8.0, 9.0, 10.0],
                   [11.0, 12.0, 13.0, 14.0, 15.0],
                   [16.0, 17.0, 18.0, 19.0, 20.0],
                   [21.0, 22.0, 23.0, 24.0, 25.0]])
    f = 3.14
    tests.append({"inputs": [A, f]})

    # Test 8: Singleton 1x1 and float
    A = jnp.array([[42.0]])
    f = 0.5
    tests.append({"inputs": [A, f]})

    # Test 9: Upper triangular 3x3 and float
    A = jnp.triu(jnp.array([[1.0, 2.0, 3.0],
                             [4.0, 5.0, 6.0],
                             [7.0, 8.0, 9.0]]))
    f = 2.5
    tests.append({"inputs": [A, f]})

    # Test 10: Diagonal 3x3 and float
    A = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
    f = 1.0
    tests.append({"inputs": [A, f]})

    return tests
