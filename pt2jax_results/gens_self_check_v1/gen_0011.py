import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a convolution, subtraction, tanh activation, subtraction and average pooling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        self.conv = jax.nn.Conv(conv_features=out_channels, kernel_size=(kernel_size, kernel_size), padding='SAME')
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = jax.nn.avg_pool

    def __call__(self, x):
        x = self.conv(x)
        x = x - self.subtract1_value
        x = jax.nn.tanh(x)
        x = x - self.subtract2_value
        x = self.avgpool(x, window_shape=(kernel_size_pool, kernel_size_pool), strides=(kernel_size_pool, kernel_size_pool), padding='VALID')
        return x

batch_size = 128
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3
subtract1_value = 0.5
subtract2_value = 0.2
kernel_size_pool = 2

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool]