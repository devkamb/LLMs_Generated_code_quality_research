import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, multiplies by a scalar, applies global average pooling, 
    another global average pooling
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    multiplier: float

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses 'SAME'/'VALID' padding, so we need to manually pad if necessary
        # PyTorch's padding is the number of zeros added to both sides, so we mimic it with jnp.pad
        # For 2D, padding is (pad_h, pad_w)
        pad_h = self.padding
        pad_w = self.padding
        if pad_h > 0 or pad_w > 0:
            x = jnp.pad(x, ((0,0), (0,0), (pad_h, pad_h), (pad_w, pad_w)))
        conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding='VALID',  # since we already padded
            use_bias=True,
        )
        x = conv_transpose(x)
        # Output padding: PyTorch adds extra size after transposed conv if needed
        # In JAX, we can pad the output if output_padding > 0
        if self.output_padding > 0:
            x = jnp.pad(
                x,
                ((0,0), (0,0), (0, self.output_padding), (0, self.output_padding))
            )
        x = x * self.multiplier
        x = jnp.mean(x, axis=(2, 3), keepdims=True)  # First global average pooling
        x = jnp.mean(x, axis=(2, 3), keepdims=True)  # Second global average pooling
        return x

batch_size = 16
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
multiplier = 0.5

def get_inputs():
    # JAX expects numpy arrays, not torch tensors
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier]