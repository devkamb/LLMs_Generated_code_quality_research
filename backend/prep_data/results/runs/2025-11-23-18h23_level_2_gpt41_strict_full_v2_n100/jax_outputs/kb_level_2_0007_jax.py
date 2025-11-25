import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, applies Mish activation, adds a value, 
    applies Hardtanh activation, and scales the output.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    add_value: float
    scale: float

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses (batch, height, width, channels) by default
        # Input is (batch, channels, height, width), so we need to transpose
        x = jnp.transpose(x, (0, 2, 3, 1))  # BCHW -> BHWC

        conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            kernel_dilation=(1, 1),
            use_bias=True,
            name="conv_transpose"
        )
        # Flax ConvTranspose does not have output_padding, so we manually pad if needed
        x = conv_transpose(x)
        # If output_padding > 0, pad the output accordingly
        if self.output_padding > 0:
            pad_h = (0, self.output_padding)
            pad_w = (0, self.output_padding)
            x = jnp.pad(x, ((0,0), pad_h, pad_w, (0,0)))

        # Mish activation: x * tanh(softplus(x))
        x = x * jnp.tanh(jax.nn.softplus(x))
        x = x + self.add_value
        # Hardtanh: clamp between -1 and 1
        x = jnp.clip(x, a_min=-1.0, a_max=1.0)
        x = x * self.scale

        # Transpose back to (batch, channels, height, width)
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size = 128
in_channels  = 64  
out_channels = 64  
height = width = 128  
kernel_size  = 3
stride       = 2  
padding      = 1
output_padding = 1
add_value = 0.5
scale = 2

def get_inputs():
    # Return a list with a single input array, shape (batch, channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width), minval=0.0, maxval=1.0)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale]