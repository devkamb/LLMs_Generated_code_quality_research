import jax
import jax.numpy as jnp

class Model:
    """
    A model that computes Kullback-Leibler Divergence for comparing two distributions.

    Parameters:
        None
    """
    def __init__(self):
        pass

    def __call__(self, predictions, targets):
        return jnp.mean(jnp.sum(targets * (jnp.log(targets) - jnp.log(predictions)), axis=-1))

batch_size = 8192 * 2
input_shape = (8192 * 2,)
dim = 1

def get_inputs():
    scale = jax.random.uniform(jax.random.PRNGKey(0), shape=())
    return [(jax.random.uniform(jax.random.PRNGKey(1), (batch_size, *input_shape)) * scale).softmax(axis=-1),
             jax.random.uniform(jax.random.PRNGKey(2), (batch_size, *input_shape)).softmax(axis=-1)]

def get_init_inputs():
    return []