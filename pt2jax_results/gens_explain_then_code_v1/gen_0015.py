import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a batch matrix multiplication, instance normalization, summation, residual addition, and multiplication.
    """
    in_features: int
    out_features: int
    eps: float = 1e-5
    momentum: float = 0.1

    def setup(self):
        self.bmm = nn.Dense(self.out_features)
        self.instance_norm = nn.LayerNorm(epsilon=self.eps)

    def __call__(self, x, y):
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
    return [jnp.random.rand(batch_size, in_features), jnp.random.rand(batch_size, out_features)]

def get_init_inputs():
    return [in_features, out_features]