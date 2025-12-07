import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A model that performs a 3D transposed convolution, followed by batch normalization, 
    two average pooling layers.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x, train=True):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to transpose
        # PyTorch uses (N, C, D, H, W)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=True,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC')
        )(x)
        x = nn.BatchNorm(use_running_average=not train, axis=-1)(x)
        # Average pooling in Flax expects (N, D, H, W, C)
        x = nn.avg_pool(x, window_shape=(2, 2, 2), strides=(2, 2, 2), padding='VALID')
        x = nn.avg_pool(x, window_shape=(2, 2, 2), strides=(2, 2, 2), padding='VALID')
        # Transpose back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 64
in_channels = 3
out_channels = 16
depth, height, width = 32, 32, 32
kernel_size = 3
stride = 2
padding = 1
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]