import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs convolution, group normalization, scaling, max pooling, and clamping.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    num_groups: int
    scale_shape: tuple
    maxpool_kernel_size: int
    clamp_min: float
    clamp_max: float

    @nn.compact
    def __call__(self, x):
        # Conv2D: (batch, in_channels, height, width) -> (batch, out_channels, height', width')
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            use_bias=True,
            padding='SAME'
        )(x)
        # GroupNorm: num_groups, axis=1 (channel axis)
        x = nn.GroupNorm(
            num_groups=self.num_groups,
            axis=1,
            epsilon=1e-5,
            use_bias=True,
            use_scale=True
        )(x)
        # Learnable scale parameter (broadcasted)
        scale = self.param('scale', nn.initializers.ones, self.scale_shape)
        x = x * scale
        # MaxPool2D: kernel_size
        x = nn.max_pool(
            x,
            window_shape=(self.maxpool_kernel_size, self.maxpool_kernel_size),
            strides=(self.maxpool_kernel_size, self.maxpool_kernel_size),
            padding='VALID'
        )
        # Clamp
        x = jnp.clip(x, self.clamp_min, self.clamp_max)
        return x

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 128, 128 
kernel_size = 3
num_groups = 16
scale_shape = (out_channels, 1, 1)
maxpool_kernel_size = 4
clamp_min = 0.0
clamp_max = 1.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max]