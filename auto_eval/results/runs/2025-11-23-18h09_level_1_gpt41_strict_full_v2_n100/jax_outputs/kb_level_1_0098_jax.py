import jax
import jax.numpy as jnp

class Model:
    """
    A model that computes Triplet Margin Loss for metric learning tasks.

    Parameters:
        margin (float): The margin between the positive and negative samples.
    """
    def __init__(self, margin=1.0):
        self.margin = margin

    def __call__(self, anchor, positive, negative):
        # Triplet Margin Loss: max(||anchor - positive|| - ||anchor - negative|| + margin, 0)
        # Default: p=2 (Euclidean)
        ap_dist = jnp.linalg.norm(anchor - positive, ord=2, axis=1)
        an_dist = jnp.linalg.norm(anchor - negative, ord=2, axis=1)
        loss = jnp.maximum(ap_dist - an_dist + self.margin, 0.0)
        return jnp.mean(loss)

batch_size = 32768
input_shape = (8192,)
dim = 1

def get_inputs():
    key = jax.random.PRNGKey(0)
    scale_key, a_key, p_key, n_key = jax.random.split(key, 4)
    scale = jax.random.uniform(scale_key, ())
    anchor = jax.random.uniform(a_key, (batch_size, *input_shape)) * scale
    positive = jax.random.uniform(p_key, (batch_size, *input_shape))
    negative = jax.random.uniform(n_key, (batch_size, *input_shape))
    return [anchor, positive, negative]

def get_init_inputs():
    return [1.0]  # Default margin