import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, layer normalization, GELU activation, and scaling.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    bias: bool = True
    eps: float = 1e-5
    scaling_factor: float = 1.0

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute
        x = jnp.transpose(x, (0, 2, 3, 4, 1))  # (N, D, H, W, C)
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)] * 3,
            use_bias=self.bias,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
        )
        x = conv(x)
        # LayerNorm over channel axis (-1)
        x = nn.LayerNorm(axis=-1, epsilon=self.eps)(x)
        x = nn.gelu(x)
        x = x * self.scaling_factor
        # Transpose back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 32
in_channels = 32
out_channels = 64
D, H, W = 16, 32, 32
kernel_size = 4
stride = 2
padding = 1
bias = True
eps = 1e-5
scaling_factor = 1.0

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, D, H, W))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias, eps, scaling_factor]