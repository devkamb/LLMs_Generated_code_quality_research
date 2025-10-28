import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs Instance Normalization.
    """
    num_features: int

    def setup(self):
        self.inorm = nn.LayerNorm()

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Instance Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, height, width).

        Returns:
            jnp.ndarray: Output tensor with Instance Normalization applied, same shape as input.
        """
        # Reshape for LayerNorm: (batch_size * num_features, height * width)
        x_reshaped = x.reshape(-1, x.shape[2] * x.shape[3])
        x_normalized = self.inorm(x_reshaped)
        # Reshape back to original dimensions
        return x_normalized.reshape(x.shape)

batch_size = 112  # heavier workload
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [features]