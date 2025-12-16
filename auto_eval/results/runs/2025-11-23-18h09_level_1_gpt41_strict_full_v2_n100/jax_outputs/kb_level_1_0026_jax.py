import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs Batch Normalization.
    """
    num_features: int

    @nn.compact
    def __call__(self, x):
        """
        Applies Batch Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, *).

        Returns:
            jnp.ndarray: Output tensor with Batch Normalization applied, same shape as input.
        """
        bn = nn.BatchNorm(use_running_average=False, axis=1, momentum=0.1, epsilon=1e-5, use_bias=True, use_scale=True)
        return bn(x)

batch_size = 64
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [features]