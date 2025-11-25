import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A model that performs a matrix multiplication, scaling, and residual addition.

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        scaling_factor (float): Scaling factor to apply after matrix multiplication.
    """
    in_features: int
    out_features: int
    scaling_factor: float

    def setup(self):
        self.matmul = nn.Dense(self.out_features, use_bias=True)

    def __call__(self, x):
        """
        Forward pass of the model.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).

        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_features).
        """
        x = self.matmul(x)
        original_x = jnp.array(x)  # clone/detach not needed in JAX; arrays are immutable
        x = x * self.scaling_factor
        x = x + original_x
        return x

batch_size = 16384
in_features = 4096
out_features = 4096
scaling_factor = 0.5

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor]