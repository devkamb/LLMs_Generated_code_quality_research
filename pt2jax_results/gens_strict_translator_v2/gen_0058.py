import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a convolution, applies Mish, and another Mish.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        self.conv = jax.nn.Conv(features=out_channels, kernel_size=(kernel_size, kernel_size), padding='SAME')

    def __call__(self, x):
        x = self.conv(x)
        x = jax.nn.mish(x)
        x = jax.nn.mish(x)
        return x

batch_size   = 64  
in_channels  = 64  
out_channels = 128  
height = width = 256
kernel_size = 3

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]