import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, followed by two max pooling layers and a sum operation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int

    @nn.compact
    def __call__(self, x):
        # ConvTranspose3d in PyTorch: (N, C_in, D, H, W) -> (N, C_out, D_out, H_out, W_out)
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=True,
            dimension_numbers=('NCDHW', 'OIDHW', 'NCDHW')
        )(x)
        # MaxPool3d with kernel_size=2
        x = nn.max_pool(
            x,
            window_shape=(1, 2, 2, 2, 1),
            strides=(1, 2, 2, 2, 1),
            padding='VALID'
        )
        # MaxPool3d with kernel_size=3
        x = nn.max_pool(
            x,
            window_shape=(1, 3, 3, 3, 1),
            strides=(1, 3, 3, 3, 1),
            padding='VALID'
        )
        # Sum over channel dimension (axis=1), keepdim=True
        x = jnp.sum(x, axis=1, keepdims=True)
        return x

batch_size = 16
in_channels = 32
out_channels = 64
depth, height, width = 32, 32, 32
kernel_size = 5
stride = 2
padding = 2

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]