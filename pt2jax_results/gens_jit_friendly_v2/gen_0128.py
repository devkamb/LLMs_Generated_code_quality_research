import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)

    def forward(self, x):
        x = jax.nn.conv_transpose(x, self.kernel_size, self.stride, self.padding, self.out_channels)
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)
        x = x * jax.nn.sigmoid(x + 3) / 6
        x = x - self.bias
        x = jnp.clip(x, -1, 1)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = (self.kernel_size, self.kernel_size, self.kernel_size)
stride = (self.stride, self.stride, self.stride)
padding = (self.padding, self.padding, self.padding)
bias_shape = (1, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]