import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs Group Normalization.
    """
    num_features: int
    num_groups: int

    def setup(self):
        self.gn = nn.GroupNorm(num_groups=self.num_groups, num_channels=self.num_features)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Group Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, *).

        Returns:
            jnp.ndarray: Output tensor with Group Normalization applied, same shape as input.
        """
        return self.gn(x)

batch_size = 112  # scaled up
features = 64
num_groups = 8
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [features, num_groups]  # num_features