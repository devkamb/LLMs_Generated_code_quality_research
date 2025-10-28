import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    bias: bool = False

    def setup(self):
        self.conv1d = nn.Conv(features=self.out_channels, kernel_size=(1, 1), use_bias=self.bias)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv1d(x)

# Test code
batch_size = 16
in_channels = 64
out_channels = 128
width = 1024
height = 1024

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels]