import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    dim: int

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(x, axis=self.dim, keepdims=True)

batch_size = 128
dim1 = 4096
dim2 = 4095
reduce_dim = 1

def get_inputs() -> list:
    x = jnp.random.rand(batch_size, dim1, dim2).astype(jnp.float32)
    return [x]

def get_init_inputs() -> list:
    return [reduce_dim]