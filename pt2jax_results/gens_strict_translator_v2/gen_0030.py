import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a transposed convolution, subtracts a bias term, and applies tanh activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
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
        x = x - self.bias
        x = jax.nn.tanh(x)
        return x

batch_size = 32
in_channels  = 64  
out_channels = 64  
height = width = 256 
kernel_size = 4
bias_shape = (out_channels, 1, 1)

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]