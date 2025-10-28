import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    bias_shape: tuple

    def setup(self):
        self.conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding))
        )
        self.bias = self.param('bias', nn.initializers.normal(), self.bias_shape)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)
        x = x * jax.nn.sigmoid(x + 3) / 6
        x = x - self.bias
        x = jnp.clip(x, -1, 1)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
bias_shape = (1, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]