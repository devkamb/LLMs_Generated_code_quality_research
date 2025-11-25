import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs average pooling, 3D transposed convolution, clamping,
    spatial softmax, and multiplication by a learnable scale.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    pool_kernel_size: int
    clamp_min: float
    clamp_max: float

    @nn.compact
    def __call__(self, x):
        # Average Pooling 3D
        x = nn.avg_pool(
            x,
            window_shape=(self.pool_kernel_size, self.pool_kernel_size, self.pool_kernel_size),
            strides=(self.pool_kernel_size, self.pool_kernel_size, self.pool_kernel_size),
            padding='VALID'
        )
        # ConvTranspose3D
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            kernel_init=nn.initializers.lecun_normal(),
            use_bias=True
        )(x)
        # Output padding for ConvTranspose3D
        # Flax does not support output_padding directly, so we manually pad if needed
        if self.output_padding > 0:
            pad = self.output_padding
            x = jnp.pad(
                x,
                ((0, 0), (0, 0), (0, pad), (0, pad), (0, pad)),
                mode='constant'
            )
            # Crop to match PyTorch's output shape if needed
            # (No cropping here, as we only add output_padding)
        # Clamp
        x = jnp.clip(x, self.clamp_min, self.clamp_max)
        # Spatial softmax
        b, c, d, h, w = x.shape
        x_flat = x.reshape((b, c, -1))
        x_flat = jax.nn.softmax(x_flat, axis=2)
        x = x_flat.reshape((b, c, d, h, w))
        # Learnable scale
        scale = self.param('scale', nn.initializers.ones, (1, self.out_channels, 1, 1, 1))
        x = x * scale
        return x

batch_size = 32
in_channels = 32
out_channels = 64
depth, height, width = 32, 64, 64
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
pool_kernel_size = 2
clamp_min = 0.0
clamp_max = 1.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max]