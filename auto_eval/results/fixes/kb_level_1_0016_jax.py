import jax.numpy as jnp
from flax import linen as nn
import jax

class Model(nn.Module):
    dim: int = 1
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        softmax_output = jax.nn.softmax(x, axis=self.dim)
        return jnp.log(softmax_output + jnp.finfo(softmax_output.dtype).eps)

batch_size = 4096
dim = 393216

def get_inputs():
    x = jnp.random.rand(batch_size, dim).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return []