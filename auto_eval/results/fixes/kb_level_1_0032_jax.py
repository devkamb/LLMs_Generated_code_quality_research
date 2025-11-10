import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        norm = jnp.linalg.norm(x, ord=2, axis=1, keepdims=True)
        return jnp.where(norm > 0, x / norm, x)

batch_size = 32768
dim = 65535

def get_inputs():
    x = jnp.random.rand(batch_size, dim).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return []