import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, adds a bias term, clamps, scales, clamps, and divides.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    bias_shape: tuple
    scaling_factor: float

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses (batch, height, width, channels) by default
        # Input is (batch, in_channels, height, width) in PyTorch, so we need to transpose
        x = jnp.transpose(x, (0, 2, 3, 1))  # to (batch, height, width, channels)
        conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            kernel_init=nn.initializers.lecun_normal(),
            use_bias=False,
        )
        x = conv_transpose(x)
        # Output shape: (batch, new_height, new_width, out_channels)
        # Add bias: shape (out_channels, 1, 1) in PyTorch, so (1, 1, 1, out_channels) in Flax
        bias = self.param('bias', nn.initializers.normal(), (1, 1, 1, self.out_channels))
        x = x + bias
        x = jnp.clip(x, a_min=0.0, a_max=1.0)
        x = x * self.scaling_factor
        x = jnp.clip(x, a_min=0.0, a_max=1.0)
        x = x / self.scaling_factor
        # Transpose back to (batch, channels, height, width)
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size = 128
in_channels  = 64  
out_channels = 64  
height = width = 128 
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1)
scaling_factor = 2.0

def get_inputs():
    # Return a list with a single JAX array of shape (batch, in_channels, height, width)
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor]