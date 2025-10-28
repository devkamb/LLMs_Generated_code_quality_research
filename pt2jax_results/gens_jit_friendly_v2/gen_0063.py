import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Instance Normalization.
    """
    def __init__(self, num_features: int):
        """
        Initializes the InstanceNorm layer.

        Args:
            num_features (int): Number of features in the input tensor.
        """
        self.num_features = num_features

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Instance Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, height, width).

        Returns:
            jnp.ndarray: Output tensor with Instance Normalization applied, same shape as input.
        """
        mean = jnp.mean(x, axis=(2, 3), keepdims=True)
        var = jnp.var(x, axis=(2, 3), keepdims=True)
        x_normalized = (x - mean) / jnp.sqrt(var + 1e-5)
        return x_normalized

batch_size = 112  # heavier workload
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [features]