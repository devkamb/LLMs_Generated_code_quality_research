import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed 3D convolution, multiplies by a scalar, applies max pooling, 
    global average pooling, and clamps the output.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    scale: float
    maxpool_kernel_size: int

    @nn.compact
    def __call__(self, x):
        # ConvTranspose3d in PyTorch: (N, C_in, D, H, W) -> (N, C_out, D_out, H_out, W_out)
        # Flax does not have ConvTranspose3d, so we use ConvTranspose with 3 spatial dims
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=True,
            dimension_numbers=('NCDHW', 'OIDHW', 'NCDHW')
        )(x)
        x = x * self.scale
        # MaxPool3d
        x = nn.max_pool(
            x,
            window_shape=(self.maxpool_kernel_size, self.maxpool_kernel_size, self.maxpool_kernel_size),
            strides=(self.maxpool_kernel_size, self.maxpool_kernel_size, self.maxpool_kernel_size),
            padding='VALID'
        )
        # Global average pooling to (N, C, 1, 1, 1)
        x = jnp.mean(x, axis=(2, 3, 4), keepdims=True)
        x = jnp.clip(x, a_min=0, a_max=1)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
scale = 0.5
maxpool_kernel_size = 2

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size]