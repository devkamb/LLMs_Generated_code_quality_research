import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        norm = jnp.linalg.norm(x, ord='fro', axis=(-2, -1), keepdims=True)
        return x / norm

batch_size = 112
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jnp.random.rand(batch_size, features, dim1, dim2).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return []