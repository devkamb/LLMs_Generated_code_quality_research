import jax.numpy as jnp
from typing import List, Dict, Any

def get_standard_jax_tests() -> List[Dict[str, Any]]:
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
