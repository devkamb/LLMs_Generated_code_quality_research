import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D convolution, applies LeakyReLU, sums with a tensor, clamps, and applies GELU activation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    sum_tensor_shape: tuple

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1, 1, 1),
            padding='SAME',
            use_bias=True
        )(x)
        x = jax.nn.leaky_relu(x, negative_slope=0.2)
        sum_tensor = self.param(
            'sum_tensor',
            nn.initializers.normal(),
            self.sum_tensor_shape
        )
        x = x + sum_tensor
        x = jnp.clip(x, a_min=-1.0, a_max=1.0)
        x = jax.nn.gelu(x)
        return x

batch_size = 128
in_channels = 8
out_channels = 64
depth, height, width = 16, 64, 64
kernel_size = 3
sum_tensor_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, sum_tensor_shape]