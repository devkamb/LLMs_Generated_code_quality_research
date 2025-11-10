import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass

    def __call__(self, predictions, targets):
        clipped_values = jnp.clip(1 - predictions * targets, a_min=0, a_max=None)
        return jnp.mean(clipped_values)

batch_size = 32768
input_shape = (1,)

def get_inputs():
    predictions = jnp.random.rand(batch_size, *input_shape)
    targets = jnp.random.randint(0, 2, (batch_size,)).astype(jnp.float32) * 2 - 1
    return predictions, targets

def get_init_inputs():
    return []