import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a batch matrix multiplication, instance normalization, summation, residual addition, and multiplication.
    """
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        self.bmm = jax.nn.Dense(out_features)
        self.instance_norm = jax.nn.LayerNorm(epsilon=eps, momentum=momentum)

    def forward(self, x, y):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).
            y (jnp.ndarray): Input tensor of shape (batch_size, out_features).

        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_features).
        """
        x = self.bmm(x)
        x = self.instance_norm(x)
        x = x + y
        x = x * y
        return x

batch_size = 1024  # Increased batch size
in_features = 8192  # Increased input features
out_features = 8192  # Increased output features

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_features)), 
            jax.random.uniform(jax.random.PRNGKey(1), (batch_size, out_features))]

def get_init_inputs():
    return [in_features, out_features]