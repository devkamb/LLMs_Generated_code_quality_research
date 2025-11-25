import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, followed by a sum, 
    a residual add, a multiplication, and another residual add.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute
        # Input x is (N, C, D, H, W) -> (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=False,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
        )
        x = conv_transpose(x)
        # output_padding is not directly supported in Flax, so we manually pad if needed
        if self.output_padding != 0:
            pad = self.output_padding
            x = jnp.pad(x, ((0,0), (0,pad), (0,pad), (0,pad), (0,0)))
        original_x = jnp.array(x)
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        # bias shape: (out_channels, 1, 1, 1), need to broadcast to (N, D, H, W, C)
        # Flax output: (N, D, H, W, C), bias: (C, 1, 1, 1)
        # So reshape bias to (1, 1, 1, 1, C) and broadcast
        bias_broadcast = bias.reshape((1, 1, 1, 1, -1))
        x = x + bias_broadcast
        x = x + original_x
        x = x * original_x
        x = x + original_x
        # Return to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 16
in_channels = 32
out_channels = 64
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    # Return a list with a single input array, shape (batch_size, in_channels, depth, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]