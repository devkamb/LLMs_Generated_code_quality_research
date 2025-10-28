import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: tuple
    stride: int = 1
    padding: tuple = (0, 0)
    dilation: tuple = (1, 1)
    bias: bool = False

    def setup(self):
        self.conv2d = nn.Conv(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=(self.stride, self.stride),
            padding=((self.padding[0], self.padding[0]), (self.padding[1], self.padding[1])),
            dilation=self.dilation,
            use_bias=self.bias
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv2d(x)

# Test code
batch_size = 8
in_channels = 32
out_channels = 64
kernel_size = (5, 9)
width = 512
height = 512
stride = 1
padding = (2, 4)
dilation = (2, 3)

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]