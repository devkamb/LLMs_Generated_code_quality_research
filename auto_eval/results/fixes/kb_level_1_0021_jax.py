import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.logaddexp(x, 0.0)

batch_size = 4096
dim = 393216

def get_inputs() -> list:
    x = jnp.random.rand(batch_size, dim).astype(jnp.float32)
    return [x]

def get_init_inputs() -> list:
    return []