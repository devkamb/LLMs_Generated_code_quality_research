import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        self.conv1d_transpose = jax.nn.ConvTranspose(
            features=out_channels,
            kernel_size=kernel_size,
            strides=stride,
            padding=padding,
            dilation=dilation,
            use_bias=bias
        )
        
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv1d_transpose(x)

# Test code
batch_size = 16
in_channels = 32
out_channels = 64
kernel_size = 3
# long sequence
length = 131072
stride = 2
padding = 1
dilation = 2

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, length))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]