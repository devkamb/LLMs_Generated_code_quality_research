import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        self.conv = jax.nn.Conv(features=out_channels, kernel_size=(kernel_size, kernel_size), padding='SAME')
        self.constant_value = constant_value
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)
        self.scaling_factor = scaling_factor

    def __call__(self, x):
        x = self.conv(x)
        x = jnp.minimum(x, self.constant_value)
        x = x + self.bias
        x = x * self.scaling_factor
        return x

batch_size = 128
in_channels = 64
out_channels = 128
height = width = 128
kernel_size = 3
constant_value = 0.5
bias_shape = (out_channels, 1, 1)
scaling_factor = 2.0

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor]