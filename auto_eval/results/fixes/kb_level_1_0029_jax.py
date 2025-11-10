import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_features: int
    eps: float = 1e-5

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        rms = jnp.sqrt(jnp.mean(x ** 2, axis=(1, 2, 3), keepdims=True) + self.eps)
        return x / rms

batch_size = 112
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jnp.random.rand(batch_size, features, dim1, dim2).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return [features]