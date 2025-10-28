import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a transposed convolution, adds a bias term, clamps, scales, clamps, and divides.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        self.conv_transpose = jax.nn.ConvTranspose(
            features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=((padding, padding), (padding, padding)),
            output_padding=(output_padding, output_padding)
        )
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape) 
        self.scaling_factor = scaling_factor

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x + self.bias
        x = jnp.clip(x, 0.0, 1.0)
        x = x * self.scaling_factor
        x = jnp.clip(x, 0.0, 1.0)
        x = x / self.scaling_factor
        return x

batch_size = 128
in_channels  = 64  
out_channels = 64  
height = width = 128 
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1)
scaling_factor = 2.0

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor]