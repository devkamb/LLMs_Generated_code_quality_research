import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a 3D convolution, applies Mish activation, and then applies Tanh activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.conv = jax.nn.Conv3D(out_channels, kernel_size, strides=stride, padding=padding)

    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, D, H, W).

        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_channels, D', H', W').
        """
        x = self.conv(x)
        x = jax.nn.mish(x)
        x = jax.nn.tanh(x)
        return x

batch_size = 16
in_channels = 32
out_channels = 64
D, H, W = 32, 64, 64
kernel_size = 3

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]