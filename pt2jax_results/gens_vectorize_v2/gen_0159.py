import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Group Normalization.
    """
    def __init__(self, num_features: int, num_groups: int):
        """
        Initializes the GroupNorm layer.

        Args:
            num_features (int): Number of features in the input tensor.
            num_groups (int): Number of groups to divide the channels into.
        """
        self.num_groups = num_groups
        self.num_features = num_features

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Group Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, *).

        Returns:
            jnp.ndarray: Output tensor with Group Normalization applied, same shape as input.
        """
        N, C, *dims = x.shape
        x = x.reshape(N, self.num_groups, C // self.num_groups, *dims)
        mean = jnp.mean(x, axis=(2,), keepdims=True)
        var = jnp.var(x, axis=(2,), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + 1e-5)
        return x.reshape(N, C, *dims)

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