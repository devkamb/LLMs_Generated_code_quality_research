"""Tests for PyTorch sample tests functionality."""

import torch
from sample_tests.sample_tests_pytorch import (
    get_standard_pytorch_tests_2_matrices,
    get_standard_pytorch_tests_1_matrix,
    get_standard_pytorch_tests_3_matrices,
    get_standard_pytorch_tests_matrix_with_float
)


class TestPyTorchTwoMatrices:
    """Test PyTorch two matrices test case generation."""
    
    def test_get_standard_pytorch_tests_2_matrices_count(self):
        """Test function returns correct number of test cases."""
        tests = get_standard_pytorch_tests_2_matrices()
        assert len(tests) == 10
    
    def test_get_standard_pytorch_tests_2_matrices_structure(self):
        """Test each test case has correct structure with two tensors."""
        tests = get_standard_pytorch_tests_2_matrices()
        for test in tests:
            assert isinstance(test, dict)
            assert "inputs" in test
            assert len(test["inputs"]) == 2
            assert all(isinstance(input_tensor, torch.Tensor) for input_tensor in test["inputs"])
    
    def test_get_standard_pytorch_tests_2_matrices_values(self):
        """Test first test case contains expected values."""
        tests = get_standard_pytorch_tests_2_matrices()
        first_test = tests[0]
        A, B = first_test["inputs"]
        
        expected_A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        expected_B = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        
        assert torch.allclose(A, expected_A)
        assert torch.allclose(B, expected_B)


class TestPyTorchOneMatrix:
    """Test PyTorch one matrix test case generation."""
    
    def test_get_standard_pytorch_tests_1_matrix_count(self):
        """Test function returns correct number of test cases."""
        tests = get_standard_pytorch_tests_1_matrix()
        assert len(tests) == 10
    
    def test_get_standard_pytorch_tests_1_matrix_structure(self):
        """Test each test case has correct structure with one tensor."""
        tests = get_standard_pytorch_tests_1_matrix()
        for test in tests:
            assert isinstance(test, dict)
            assert "inputs" in test
            assert len(test["inputs"]) == 1
            assert isinstance(test["inputs"][0], torch.Tensor)
    
    def test_get_standard_pytorch_tests_1_matrix_dimensions(self):
        """Test matrices have appropriate dimensions."""
        tests = get_standard_pytorch_tests_1_matrix()
        for test in tests:
            matrix = test["inputs"][0]
            assert len(matrix.shape) == 2  


class TestPyTorchThreeMatrices:
    """Test PyTorch three matrices test case generation."""
    
    def test_get_standard_pytorch_tests_3_matrices_count(self):
        """Test function returns correct number of test cases."""
        tests = get_standard_pytorch_tests_3_matrices()
        assert len(tests) == 10
    
    def test_get_standard_pytorch_tests_3_matrices_structure(self):
        """Test each test case has correct structure with three tensors."""
        tests = get_standard_pytorch_tests_3_matrices()
        for test in tests:
            assert isinstance(test, dict)
            assert "inputs" in test
            assert len(test["inputs"]) == 3
            assert all(isinstance(input_tensor, torch.Tensor) for input_tensor in test["inputs"])
    
    def test_get_standard_pytorch_tests_3_matrices_dimensions(self):
        """Test all inputs are 2D tensors."""
        tests = get_standard_pytorch_tests_3_matrices()
        for test in tests:
            for matrix in test["inputs"]:
                assert len(matrix.shape) == 2


class TestPyTorchMatrixWithFloat:
    """Test PyTorch matrix with float test case generation."""
    
    def test_get_standard_pytorch_tests_matrix_with_float_count(self):
        """Test function returns correct number of test cases."""
        tests = get_standard_pytorch_tests_matrix_with_float()
        assert len(tests) == 10
    
    def test_get_standard_pytorch_tests_matrix_with_float_structure(self):
        """Test each test case has correct structure with matrix and float."""
        tests = get_standard_pytorch_tests_matrix_with_float()
        for test in tests:
            assert isinstance(test, dict)
            assert "inputs" in test
            assert len(test["inputs"]) == 2
            assert isinstance(test["inputs"][0], torch.Tensor)
            assert isinstance(test["inputs"][1], (int, float))
    
    def test_get_standard_pytorch_tests_matrix_with_float_types(self):
        """Test matrix input is 2D and scalar is numeric."""
        tests = get_standard_pytorch_tests_matrix_with_float()
        for test in tests:
            matrix, scalar = test["inputs"]
            assert len(matrix.shape) == 2  
            assert isinstance(scalar, (int, float)) 
