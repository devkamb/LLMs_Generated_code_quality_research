import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        self.conv_kernel = jax.random.normal(jax.random.PRNGKey(0), (out_channels, in_channels, kernel_size, kernel_size))
        self.multiplier = jax.random.normal(jax.random.PRNGKey(1), multiplier_shape)

    def forward(self, x):
        x = self.conv2d(x, self.conv_kernel)
        x = x * self.multiplier
        x = jax.nn.leaky_relu(x)
        x = jax.nn.gelu(x)
        return x

    @staticmethod
    def conv2d(x, kernel):
        return jax.lax.conv_general_dilated(
            x,
            kernel,
            window_strides=(1, 1),
            padding='SAME',
            dimension_numbers=('NCHW', 'OIHW', 'NCHW')
        )

batch_size = 64
in_channels = 64
out_channels = 64
height, width = 256, 256
kernel_size = 3
multiplier_shape = (out_channels, 1, 1)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(2), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, multiplier_shape]