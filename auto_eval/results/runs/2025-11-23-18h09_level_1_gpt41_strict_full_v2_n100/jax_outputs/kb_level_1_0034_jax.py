import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs Layer Normalization.
    """
    normalized_shape: tuple

    @nn.compact
    def __call__(self, x):
        """
        Applies Layer Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (*, normalized_shape).

        Returns:
            jnp.ndarray: Output tensor with Layer Normalization applied, same shape as input.
        """
        ln = nn.LayerNorm(axis=tuple(range(-len(self.normalized_shape), 0)),
                          epsilon=1e-5,
                          use_bias=True,
                          use_scale=True)
        return ln(x)

batch_size = 16
features = 64
dim1 = 256
dim2 = 256

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [(features, dim1, dim2)]