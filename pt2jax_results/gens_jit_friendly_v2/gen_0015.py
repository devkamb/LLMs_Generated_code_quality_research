import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a batch matrix multiplication, instance normalization, summation, residual addition, and multiplication.
    """
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        self.bmm_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))
        self.eps = eps
        self.momentum = momentum

    def instance_norm(self, x):
        mean = jnp.mean(x, axis=(0, 2, 3), keepdims=True)
        var = jnp.var(x, axis=(0, 2, 3), keepdims=True)
        x_normalized = (x - mean) / jnp.sqrt(var + self.eps)
        return x_normalized

    def __call__(self, x, y):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).
            y (jnp.ndarray): Input tensor of shape (batch_size, out_features).

        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_features).
        """
        x = jnp.dot(x, self.bmm_weights)
        x = self.instance_norm(x.reshape(-1, self.bmm_weights.shape[1], 1, 1)).reshape(-1, self.bmm_weights.shape[1])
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