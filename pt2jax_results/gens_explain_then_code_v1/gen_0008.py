import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    bias_shape: tuple

    def setup(self):
        self.conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            padding='SAME'
        )
        self.bias = self.param('bias', nn.initializers.normal(), self.bias_shape)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = jnp.mean(x, axis=(2, 3), keepdims=True)  # Global average pooling
        x = x + self.bias
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)  # Log-sum-exp
        x = jnp.sum(x, axis=(2, 3))  # Sum
        x = x * 10.0  # Multiplication
        return x

batch_size = 16
in_channels = 64
out_channels = 128
height = width = 512
kernel_size = 3
bias_shape = (out_channels, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]