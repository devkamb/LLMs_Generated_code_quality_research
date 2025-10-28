import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a 3D transposed convolution, LogSumExp, HardSwish, subtraction, clamp operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        self.conv_transpose = jax.nn.ConvTranspose3D(out_channels, kernel_size, strides=(stride, stride, stride), padding=((padding, padding), (padding, padding), (padding, padding)))
        self.bias = jnp.random.randn(*bias_shape)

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