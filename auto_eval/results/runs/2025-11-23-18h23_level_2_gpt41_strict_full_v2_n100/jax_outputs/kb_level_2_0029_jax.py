import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A model that performs a convolution transpose, minimum operation, sum operation, GELU activation and addition.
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
        # Flax ConvTranspose2D expects (N, H, W, C), so we need to transpose
        x = jnp.transpose(x, (0, 2, 3, 1))  # (N, H, W, C)
        conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            kernel_init=nn.initializers.lecun_normal(),
            use_bias=False,
        )
        x = conv_transpose(x)
        # Output shape: (N, H_out, W_out, out_channels)
        # Mimic output_padding by cropping or padding as needed
        if self.output_padding != 0:
            # Add output_padding to H and W
            pad = self.output_padding
            x = jnp.pad(x, ((0,0), (0,pad), (0,pad), (0,0)))
        # Now, min along channel dimension (last axis)
        x = jnp.min(x, axis=-1, keepdims=True)  # (N, H_out, W_out, 1)
        # Sum along height dimension (axis=1)
        x = jnp.sum(x, axis=1, keepdims=True)  # (N, 1, W_out, 1)
        # GELU activation
        x = nn.gelu(x)
        # Add bias (broadcasted)
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        x = x + bias
        # Transpose back to (N, C, H, W) for consistency with PyTorch
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size = 16
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (1, 1, 1)

def get_inputs():
    # Return a list with a single input array of shape (batch_size, in_channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]