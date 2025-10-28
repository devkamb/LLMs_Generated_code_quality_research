import jax
import jax.numpy as jnp

class Model:
    """
    A model that computes Smooth L1 (Huber) Loss for regression tasks.

    Parameters:
        None
    """
    def __init__(self):
        pass

    def forward(self, predictions, targets):
        return jnp.mean(jnp.where(jnp.abs(predictions - targets) < 1, 
                                  0.5 * jnp.square(predictions - targets), 
                                  jnp.abs(predictions - targets) - 0.5))

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    scale = jax.random.uniform(jax.random.PRNGKey(0), shape=())
    return [jax.random.uniform(jax.random.PRNGKey(1), (batch_size, *input_shape)) * scale,
            jax.random.uniform(jax.random.PRNGKey(2), (batch_size, *input_shape))]

def get_init_inputs():
    return []