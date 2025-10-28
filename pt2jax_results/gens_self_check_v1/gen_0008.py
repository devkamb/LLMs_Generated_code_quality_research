import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a transposed convolution, global average pooling, adds a bias, applies log-sum-exp, sum, and multiplication.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        self.conv_transpose = jax.nn.ConvTranspose(
            features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(1, 1),
            padding='SAME'
        )
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = jnp.mean(x, axis=(2, 3), keepdims=True)  # Global average pooling
        x = x + self.bias
        x = jax.nn.logsumexp(x, axis=1, keepdims=True)  # Log-sum-exp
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
    return [jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]