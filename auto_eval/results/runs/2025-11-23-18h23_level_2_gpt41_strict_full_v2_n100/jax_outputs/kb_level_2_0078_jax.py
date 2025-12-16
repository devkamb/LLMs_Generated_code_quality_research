import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a GEMM, followed by a max operation, subtraction, and GELU activation.
    """
    in_features: int
    out_features: int
    max_dim: int

    @nn.compact
    def __call__(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, in_features)

        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        x = nn.Dense(self.out_features)(x)
        x = jnp.max(x, axis=self.max_dim, keepdims=True)
        x = x - jnp.mean(x, axis=1, keepdims=True)
        x = nn.gelu(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
max_dim = 1

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, max_dim]