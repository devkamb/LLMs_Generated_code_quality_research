```python
import jax
import jax.numpy as jnp

# API swaps & pitfalls:
# - torch.matmul       -> jnp.matmul
# - torch.rand(N, N)    -> jax.random.uniform(key, (N, N))
# - torch.Tensor        -> jnp.ndarray
# - JAX uses explicit PRNGKey splitting; arrays are immutable; manage key state manually

class Model:
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """
    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        return jnp.matmul(A, B)

N = 2048 * 2
_key = jax.random.PRNGKey(0)

def get_inputs():
    global _key
    # split the key for reproducible randomness
    _key, k1, k2 = jax.random.split(_key, 3)
    A = jax.random.uniform(k1, (N, N))
    B = jax.random.uniform(k2, (N, N))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

if __name__ == "__main__":
    model = Model()
    A, B = get_inputs()
    C = model(A, B)
    print("Output shape:", C.shape)
    # Example check: should be (N, N)
```