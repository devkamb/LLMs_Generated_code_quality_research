import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        self.conv1d = jax.nn.Conv(conv_features=out_channels, kernel_size=(1, 1), use_bias=bias)

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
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