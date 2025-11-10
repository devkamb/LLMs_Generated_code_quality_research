import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    normalized_shape: tuple

    def setup(self):
        self.ln = nn.LayerNorm(normalized_shape=self.normalized_shape)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.ln(x)

batch_size = 16
features = 64
dim1 = 256
dim2 = 256

def get_inputs() -> list:
    x = jnp.random.rand(batch_size, features, dim1, dim2).astype(jnp.float32)
    return [x]

def get_init_inputs() -> list:
    return [(features, dim1, dim2)]