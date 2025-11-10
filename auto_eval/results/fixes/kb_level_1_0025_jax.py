import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.clip(x, -1.0, 1.0)

batch_size = 4096
dim = 393216

def get_inputs() -> list:
    x = jnp.random.uniform(-1.0, 1.0, (batch_size, dim))
    return [x]

def get_init_inputs() -> list:
    return []