import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    alpha: float = 1.0

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(x > 0, x, self.alpha * (jnp.exp(x) - 1))

batch_size = 4096
dim = 393216

def get_inputs() -> list:
    x = jnp.random.rand(batch_size, dim).astype(jnp.float32)
    return [x]

def get_init_inputs() -> list:
    return [1.0]