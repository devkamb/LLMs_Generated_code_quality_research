import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A 3D convolutional transpose layer followed by Batch Normalization and subtraction.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    bias: bool = True

    @nn.compact
    def __call__(self, x, train=True):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute axes
        # PyTorch: (N, C, D, H, W)
        # Flax:    (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=self.bias,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC')
        )(x)
        x = nn.BatchNorm(use_running_average=not train, axis=-1, momentum=0.9, epsilon=1e-5)(x)
        # Subtract mean along spatial dimensions (D, H, W)
        mean = jnp.mean(x, axis=(1, 2, 3), keepdims=True)
        x = x - mean
        # Convert back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 16
in_channels = 16
out_channels = 32
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1

def get_inputs():
    # Return a list with a single input array, matching PyTorch's shape: (N, C, D, H, W)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]