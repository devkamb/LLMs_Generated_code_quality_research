import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a transposed convolution, multiplies by a scalar, applies global average pooling, 
    another global average pooling
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        self.conv_transpose = jax.nn.ConvTranspose(
            features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=((padding, padding), (padding, padding)),
            output_padding=(output_padding, output_padding)
        )
        self.multiplier = multiplier

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x * self.multiplier
        x = jnp.mean(x, axis=(2, 3), keepdims=True)  # First global average pooling
        x = jnp.mean(x, axis=(2, 3), keepdims=True)  # Second global average pooling
        return x

batch_size = 16
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
multiplier = 0.5

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier]