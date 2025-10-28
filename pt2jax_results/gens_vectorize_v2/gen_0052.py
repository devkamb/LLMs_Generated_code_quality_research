import jax
import jax.numpy as jnp

class Model:
    """
    A model that performs a matrix multiplication, applies Swish activation, sums with a bias term, and normalizes with GroupNorm.
    """
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        self.matmul = jax.nn.Dense(out_features)
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)
        self.group_norm = jax.nn.GroupNorm(num_groups, out_features)

    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_features).
        """
        x = self.matmul(x)
        x = jax.nn.sigmoid(x) * x  # Swish activation
        x = x + self.bias
        x = self.group_norm(x)
        return x

batch_size = 32768
in_features = 1024
out_features = 4096
num_groups = 64
bias_shape = (out_features,)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_features))]

def get_init_inputs():
    return [in_features, out_features, num_groups, bias_shape]