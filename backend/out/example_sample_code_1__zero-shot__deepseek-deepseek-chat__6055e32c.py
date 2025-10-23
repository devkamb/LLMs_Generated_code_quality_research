```python
import jax
import jax.numpy as jnp
from jax import random

class Model:
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        """
        Performs the matrix multiplication.

        Args:
        A (jnp.ndarray): Input matrix A of shape (N, N).
        B (jnp.ndarray): Input matrix B of shape (N, N).

        Returns:
        jnp.ndarray: Output matrix C of shape (N, N).
        """
        return jnp.matmul(A, B)

N = 2048 * 2

def get_inputs(key):
    key, subkey1, subkey2 = random.split(key, 3)
    A = random.normal(subkey1, (N, N))
    B = random.normal(subkey2, (N, N))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

# Example usage
key = random.PRNGKey(0)
model = Model()
inputs = get_inputs(key)
output = model(*inputs)
```

### API Swaps & Pitfalls:
1. **`torch.matmul` → `jnp.matmul`**: Direct replacement for matrix multiplication.
2. **`torch.rand` → `random.normal`**: JAX uses `random.normal` for generating random matrices. Note that JAX requires explicit handling of PRNG keys.
3. **`torch.Tensor` → `jnp.ndarray`**: JAX uses `jnp.ndarray` for tensors.
4. **RNG Handling**: JAX requires explicit PRNG key management using `random.PRNGKey` and `random.split`.