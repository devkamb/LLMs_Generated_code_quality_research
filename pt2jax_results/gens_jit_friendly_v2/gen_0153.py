import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Batch Normalization.
    """
    def __init__(self, num_features: int):
        """
        Initializes the BatchNorm layer.

        Args:
            num_features (int): Number of features in the input tensor.
        """
        self.bn = jax.nn.BatchNorm(use_running_average=False)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Batch Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, *).

        Returns:
            jnp.ndarray: Output tensor with Batch Normalization applied, same shape as input.
        """
        return self.bn(x)

batch_size = 64
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [features]