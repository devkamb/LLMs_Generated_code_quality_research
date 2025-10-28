import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        self.conv_transpose = jax.nn.ConvTranspose3D(out_channels, kernel_size, strides=(stride, stride, stride), padding=((padding, padding), (padding, padding), (padding, padding)))
        self.scale1 = scale1
        self.avg_pool = jax.nn.avg_pool3d
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)
        self.scale2 = scale2

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x * self.scale1
        x = self.avg_pool(x, window_shape=(2, 2, 2), strides=(2, 2, 2), padding='VALID')
        x = x + self.bias
        x = x * self.scale2
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
scale1 = 0.5
scale2 = 1.0
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape]