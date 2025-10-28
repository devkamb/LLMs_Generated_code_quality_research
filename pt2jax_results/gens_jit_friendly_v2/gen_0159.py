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
        self.num_features = num_features
        self.num_groups = num_groups

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Group Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, *).

        Returns:
            jnp.ndarray: Output tensor with Group Normalization applied, same shape as input.
        """
        N, C = x.shape[:2]
        G = self.num_groups

        # Reshape x to (N, G, C // G, *), assuming C is divisible by G
        x_reshaped = x.reshape(N, G, C // G, *x.shape[2:])
        
        # Compute mean and variance
        mean = jnp.mean(x_reshaped, axis=(2,), keepdims=True)
        var = jnp.var(x_reshaped, axis=(2,), keepdims=True)

        # Normalize
        x_normalized = (x_reshaped - mean) / jnp.sqrt(var + 1e-5)

        # Reshape back to original
        return x_normalized.reshape(N, C, *x.shape[2:])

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