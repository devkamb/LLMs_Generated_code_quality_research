import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.softmax(x, axis=-1)

batch_size = 4096
dim = 393216

def get_inputs() -> list:
    x = jnp.random.uniform(low=0.0, high=1.0, size=(batch_size, dim))
    return [x]

def get_init_inputs() -> list:
    return []