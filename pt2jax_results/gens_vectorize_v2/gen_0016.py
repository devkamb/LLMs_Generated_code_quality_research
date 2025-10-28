import jax
import jax.numpy as jnp

class Model:
    """
    A model that computes Hinge Loss for binary classification tasks.

    Parameters:
        None
    """
    def __init__(self):
        pass

    def forward(self, predictions, targets):
        return jnp.mean(jnp.maximum(1 - predictions * targets, 0))

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [jnp.random.rand(batch_size, *input_shape), (jnp.random.randint(0, 2, (batch_size,)).astype(float) * 2 - 1)]

def get_init_inputs():
    return []