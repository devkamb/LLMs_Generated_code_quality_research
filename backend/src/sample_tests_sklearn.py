import numpy as np
from typing import List, Dict, Any

def get_standard_sklearn_tests() -> List[Dict[str, Any]]:
    tests = []

    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0, 6.0], [7.0, 8.0]])
    tests.append({"inputs": [A, B]})

    A = np.eye(3)
    B = np.eye(3)
    tests.append({"inputs": [A, B]})

    A = np.zeros((4, 4))
    B = np.zeros((4, 4))
    tests.append({"inputs": [A, B]})

    A = np.array([[-1.0, -2.0], [-3.0, -4.0]])
    B = np.array([[-5.0, -6.0], [-7.0, -8.0]])
    tests.append({"inputs": [A, B]})

    A = np.array([[1e10, 2e10], [3e10, 4e10]])
    B = np.array([[5e10, 6e10], [7e10, 8e10]])
    tests.append({"inputs": [A, B]})

    A = np.array([[1e-10, 2e-10], [3e-10, 4e-10]])
    B = np.array([[5e-10, 6e-10], [7e-10, 8e-10]])
    tests.append({"inputs": [A, B]})

    A = np.random.rand(5, 5)
    B = np.random.rand(5, 5)
    tests.append({"inputs": [A, B]})

    A = np.array([[42.0]])
    B = np.array([[2.0]])
    tests.append({"inputs": [A, B]})

    A = np.triu(np.array([[1.0, 2.0, 3.0],
                          [4.0, 5.0, 6.0],
                          [7.0, 8.0, 9.0]]))
    B = np.triu(np.array([[9.0, 8.0, 7.0],
                          [6.0, 5.0, 4.0],
                          [3.0, 2.0, 1.0]]))
    tests.append({"inputs": [A, B]})

    A = np.diag([1.0, 2.0, 3.0])
    B = np.diag([4.0, 5.0, 6.0])
    tests.append({"inputs": [A, B]})

    return tests
