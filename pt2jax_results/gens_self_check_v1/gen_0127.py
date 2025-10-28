import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a convolution, applies activation, and then applies Batch Normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        self.conv = jax.nn.Conv(conv_features=out_channels, kernel_size=(kernel_size, kernel_size), padding='SAME')
        self.bn = jax.nn.BatchNorm(use_running_average=False, epsilon=eps, momentum=momentum)

    def __call__(self, x):
        x = self.conv(x)
        x = jnp.multiply(jax.nn.tanh(jax.nn.softplus(x)), x)
        x = self.bn(x)
        return x

batch_size = 64
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]