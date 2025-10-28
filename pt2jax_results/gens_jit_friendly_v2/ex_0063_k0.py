import jax
import jax.numpy as jnp
from jax import random

def mish(x):
    return x * jax.nn.tanh(jax.nn.softplus(x))

def model(x, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
    x = jax.nn.ConvTranspose(
        features=out_channels,
        kernel_size=(kernel_size, kernel_size),
        strides=(stride, stride),
        padding=((padding, padding), (padding, padding)),
        output_padding=(output_padding, output_padding)
    )(x)
    x = mish(x)  # Mish activation
    x = x + add_value
    x = jax.nn.hardtanh(x, min_val=-1, max_val=1)  # Hardtanh activation
    x = x * scale  # Scaling
    return x

batch_size = 128
in_channels = 64  
out_channels = 64  
height = width = 128  
kernel_size = 3
stride = 2  
padding = 1
output_padding = 1
add_value = 0.5
scale = 2

def get_inputs():
    return [random.uniform(random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale]