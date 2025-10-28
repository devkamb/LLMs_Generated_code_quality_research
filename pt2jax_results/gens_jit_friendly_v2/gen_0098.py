import jax
import jax.numpy as jnp

class Model:
    def __init__(self, margin=1.0):
        self.margin = margin

    def forward(self, anchor, positive, negative):
        return jax.nn.triplet_margin_loss(anchor, positive, negative, self.margin)

batch_size = 32768
input_shape = (8192,)
dim = 1

def get_inputs():
    scale = jax.random.uniform(jax.random.PRNGKey(0), shape=())
    return [jax.random.uniform(jax.random.PRNGKey(1), (batch_size, *input_shape)) * scale,
            jax.random.uniform(jax.random.PRNGKey(2), (batch_size, *input_shape)),
            jax.random.uniform(jax.random.PRNGKey(3), (batch_size, *input_shape))]

def get_init_inputs():
    return [1.0]  # Default margin