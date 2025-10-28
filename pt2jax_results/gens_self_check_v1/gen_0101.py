import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        self.conv_transpose = jax.nn.ConvTranspose3D(in_channels, out_channels, kernel_size, strides=(stride, stride, stride), padding=((padding, padding), (padding, padding), (padding, padding)), output_padding=(output_padding, output_padding, output_padding))
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)

    def __call__(self, x, add_input):
        x = self.conv_transpose(x)
        x = x + add_input
        x = x * jax.nn.hardswish(x)
        return x

batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_channels, D, H, W)), jax.random.normal(jax.random.PRNGKey(1), (batch_size, out_channels, D * stride, H * stride, W * stride))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]