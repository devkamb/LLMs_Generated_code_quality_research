import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, applies Swish activation, 
    group normalization, and then HardSwish activation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    groups: int
    eps: float
    bias: bool = True

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute
        # PyTorch: (N, C, D, H, W) -> Flax: (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=self.bias,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC')
        )(x)
        # Swish activation: sigmoid(x) * x
        x = jax.nn.sigmoid(x) * x
        # GroupNorm expects (N, ..., C) so NDHWC is fine
        x = nn.GroupNorm(num_groups=self.groups, epsilon=self.eps)(x)
        # HardSwish: x * relu6(x + 3) / 6
        x = x * jnp.clip(x + 3, 0, 6) / 6
        # Back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
groups = 4
eps = 1e-5

def get_inputs():
    # PyTorch: (N, C, D, H, W)
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups, eps]