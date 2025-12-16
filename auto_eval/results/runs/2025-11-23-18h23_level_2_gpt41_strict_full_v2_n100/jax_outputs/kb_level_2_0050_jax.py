import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs matrix multiplication, max pooling, sum, and scaling.
    """
    in_features: int
    out_features: int
    kernel_size: int
    scale_factor: float

    @nn.compact
    def __call__(self, x):
        # x: (batch_size, in_features)
        x = nn.Dense(self.out_features)(x)  # (batch_size, out_features)
        # Reshape for 1D max pooling: (batch_size, 1, out_features)
        x = x[:, None, :]
        # Apply 1D max pooling along the last dimension
        x = nn.max_pool(
            x,
            window_shape=(1, self.kernel_size),
            strides=(1, self.kernel_size),
            padding='VALID'
        )
        # Remove the singleton dimension: (batch_size, pooled_features)
        x = jnp.squeeze(x, axis=1)
        # Sum along features
        x = jnp.sum(x, axis=1)
        # Scale
        x = x * self.scale_factor
        return x

batch_size = 128
in_features = 32768
out_features = 32768
kernel_size = 2
scale_factor = 0.5

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_features))
    return [x]

def get_init_inputs():
    return [in_features, out_features, kernel_size, scale_factor]