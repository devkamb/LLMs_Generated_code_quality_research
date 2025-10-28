import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    bias_shape: tuple
    stride: int = 2
    padding: int = 1
    output_padding: int = 1

    def setup(self):
        self.conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding)),
            output_padding=(self.output_padding, self.output_padding)
        )
        self.bias = self.param('bias', nn.initializers.normal(), self.bias_shape)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x - self.bias
        x = jax.nn.tanh(x)
        return x

batch_size = 32
in_channels = 64  
out_channels = 64  
height = width = 256 
kernel_size = 4
bias_shape = (out_channels, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]