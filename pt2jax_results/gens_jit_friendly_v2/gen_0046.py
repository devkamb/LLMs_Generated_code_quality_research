import jax
import jax.numpy as jnp

class Model:
    def __init__(self, dim):
        self.dim = dim

    def __call__(self, x, mask):
        return jnp.cumsum(x * mask, axis=self.dim)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, *input_shape))
    mask = jax.random.randint(jax.random.PRNGKey(1), x.shape, 0, 2).astype(bool)  # Random boolean mask
    return [x, mask]

def get_init_inputs():
    return [dim]