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

    def __call__(self, predictions, targets):
        # Default beta=1.0 as in PyTorch
        beta = 1.0
        diff = predictions - targets
        abs_diff = jnp.abs(diff)
        loss = jnp.where(abs_diff < beta,
                         0.5 * (diff ** 2) / beta,
                         abs_diff - 0.5 * beta)
        # PyTorch's smooth_l1_loss default reduction is 'mean'
        return jnp.mean(loss)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    key1, key2, key3 = jax.random.split(jax.random.PRNGKey(0), 3)
    scale = jax.random.uniform(key1, ())
    x = jax.random.uniform(key2, (batch_size, *input_shape)) * scale
    y = jax.random.uniform(key3, (batch_size, *input_shape))
    return [x, y]

def get_init_inputs():
    return []