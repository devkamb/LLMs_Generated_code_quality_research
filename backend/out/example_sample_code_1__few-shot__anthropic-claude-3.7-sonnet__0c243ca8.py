```python
import jax
import jax.numpy as jnp
import flax.linen as nn

class Model(nn.Module):
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

    @nn.compact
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

def get_inputs():
    key = jax.random.PRNGKey(0)
    key1, key2 = jax.random.split(key)
    A = jax.random.uniform(key1, (N, N))
    B = jax.random.uniform(key2, (N, N))
    return [A, B]

def get_init_inputs():
    return [] # No special initialization inputs needed

# Example usage
if __name__ == "__main__":
    model = Model()
    A, B = get_inputs()
    params = model.init(jax.random.PRNGKey(0), A, B)
    output = model.apply(params, A, B)
    print(output.shape)
```