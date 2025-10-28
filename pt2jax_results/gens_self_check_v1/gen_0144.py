import jax
import jax.numpy as jnp

class Model:
    """
    A model that performs a convolution transpose, minimum operation, sum operation, GELU activation and addition.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        self.conv_transpose = jax.nn.ConvTranspose(
            features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=((padding, padding), (padding, padding)),
            output_padding=(output_padding, output_padding)
        )
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = jnp.min(x, axis=1, keepdims=True)  # Minimum operation along channel dimension
        x = jnp.sum(x, axis=2, keepdims=True)  # Sum operation along height dimension
        x = jax.nn.gelu(x)  # GELU activation
        x = x + self.bias
        return x

batch_size = 16
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (1, 1, 1)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]