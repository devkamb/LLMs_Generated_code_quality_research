import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, subtracts a bias term, and applies tanh activation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    bias_shape: tuple
    stride: int = 2
    padding: int = 1
    output_padding: int = 1

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses (batch, height, width, channels)
        # Input x is expected to be (batch, in_channels, height, width), so we need to transpose
        x = jnp.transpose(x, (0, 2, 3, 1))  # (N, H, W, C)
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            use_bias=False,
            name="conv_transpose"
        )
        x = conv(x)
        # Add output_padding by slicing or padding if needed
        if self.output_padding > 0:
            pad_h = self.output_padding
            pad_w = self.output_padding
            x = jnp.pad(x, ((0,0), (0,pad_h), (0,pad_w), (0,0)))
            # Optionally, you may want to slice to exact shape if needed

        bias = self.param('bias', jax.nn.initializers.normal(), self.bias_shape)
        # bias shape: (out_channels, 1, 1)
        # x shape: (batch, H, W, out_channels)
        # Reshape bias for broadcasting
        bias_broadcast = bias.reshape((1, 1, 1, self.out_channels))
        x = x - bias_broadcast
        x = jnp.tanh(x)
        # Transpose back to (batch, channels, height, width)
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size = 32
in_channels  = 64  
out_channels = 64  
height = width = 256 
kernel_size = 4
bias_shape = (out_channels, 1, 1)

def get_inputs():
    # Return a list with a single input array, shape (batch, in_channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]