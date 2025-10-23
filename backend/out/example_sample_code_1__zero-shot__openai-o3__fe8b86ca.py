```python
import jax
import jax.numpy as jnp

# ------------------------------------------
# Model definition
# ------------------------------------------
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


# ------------------------------------------
# Helpers mimicking the PyTorch API surface
# ------------------------------------------
N = 2048 * 2

# Global key to replicate torch's implicit global RNG
_key = jax.random.PRNGKey(0)


def get_inputs():
    global _key
    _key, subkey1, subkey2 = jax.random.split(_key, 3)
    A = jax.random.uniform(subkey1, (N, N), dtype=jnp.float32)
    B = jax.random.uniform(subkey2, (N, N), dtype=jnp.float32)
    return [A, B]


def get_init_inputs():
    return []  # No special initialization inputs needed


# ------------------------------------------
# Minimal runnable example
# ------------------------------------------
if __name__ == "__main__":
    model = Model()
    A, B = get_inputs()
    C = model(A, B)
    print(f"Output shape: {C.shape}, dtype: {C.dtype}")
```