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
        return jnp.mean(jnp.clip(1 - predictions * targets, a_min=0, a_max=None))

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, *input_shape)), 
            jax.random.randint(jax.random.PRNGKey(1), (batch_size,), 0, 2).astype(jnp.float32) * 2 - 1]

def get_init_inputs():
    return []