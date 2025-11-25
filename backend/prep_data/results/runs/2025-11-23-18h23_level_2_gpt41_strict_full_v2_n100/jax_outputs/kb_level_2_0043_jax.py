import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, applies Softmax and Sigmoid.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    bias: bool = True

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute axes
        # PyTorch: (N, C, D, H, W) -> Flax: (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=self.bias,
            # Flax does not have output_padding, so we handle it below
        )
        x = conv(x)
        # Handle output_padding manually if needed
        if self.output_padding > 0:
            pad = self.output_padding
            # Pad at the end of D, H, W
            x = jnp.pad(
                x,
                ((0, 0), (0, pad), (0, pad), (0, pad), (0, 0)),
                mode='constant'
            )
            # Crop to match PyTorch's output shape if needed
            # (PyTorch's ConvTranspose3d with output_padding can be tricky, but this is a close approximation)
        # Softmax over channel axis (axis=-1 after transpose)
        x = nn.softmax(x, axis=-1)
        x = nn.sigmoid(x)
        # Back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 16
in_channels = 32
out_channels = 64
D, H, W = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, D, H, W).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding]