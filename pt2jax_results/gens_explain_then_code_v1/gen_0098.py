import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self, margin=1.0):
        self.margin = margin

    def __call__(self, anchor, positive, negative):
        return jnp.maximum(0, jnp.linalg.norm(anchor - positive, axis=1) - jnp.linalg.norm(anchor - negative, axis=1) + self.margin)

batch_size = 32768
input_shape = (8192,)
dim = 1

def get_inputs():
    scale = random.uniform(random.PRNGKey(0), shape=())
    return [random.uniform(random.PRNGKey(1), (batch_size, *input_shape)) * scale,
            random.uniform(random.PRNGKey(2), (batch_size, *input_shape)),
            random.uniform(random.PRNGKey(3), (batch_size, *input_shape))]

def get_init_inputs():
    return [1.0]  # Default margin