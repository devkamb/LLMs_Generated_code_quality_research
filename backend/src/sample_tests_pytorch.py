import torch
from typing import List, Dict, Any

def get_standard_pytorch_tests() -> List[Dict[str, Any]]:
    """
    Returns a standard set of 10 PyTorch test cases
    (covers edge cases like zeros, negatives, large/small values, etc.).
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
