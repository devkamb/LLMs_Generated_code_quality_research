import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x, add_input):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute axes
        # PyTorch: (N, C, D, H, W)
        # JAX/Flax: (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        add_input = jnp.transpose(add_input, (0, 2, 3, 4, 1))

        conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)] * 3,
            use_bias=False,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
            transpose_kernel=True,
        )
        x = conv_transpose(x)

        # Output padding: manually crop if needed
        # Flax ConvTranspose does not have output_padding, so we crop to match add_input shape
        if x.shape != add_input.shape:
            # Crop x to match add_input shape
            crop_d = x.shape[1] - add_input.shape[1]
            crop_h = x.shape[2] - add_input.shape[2]
            crop_w = x.shape[3] - add_input.shape[3]
            x = x[:, 
                  (crop_d // 2):(x.shape[1] - (crop_d - crop_d // 2)),
                  (crop_h // 2):(x.shape[2] - (crop_h - crop_h // 2)),
                  (crop_w // 2):(x.shape[3] - (crop_w - crop_w // 2)),
                  :
            ]

        # Add bias
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        # bias_shape: (out_channels, 1, 1, 1, 1) in PyTorch (C,1,1,1,1)
        # In JAX: (C,1,1,1,1) but we need to broadcast to (N, D, H, W, C)
        # So we reshape to (1,1,1,1,C) and add
        bias = jnp.reshape(bias, (1, 1, 1, 1, self.out_channels))
        x = x + bias

        x = x + add_input

        # HardSwish: x * relu6(x + 3) / 6
        def hardswish(x):
            return x * jnp.clip(x + 3, 0, 6) / 6

        x = x * hardswish(x)

        # Transpose back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    # JAX uses numpy arrays, not torch tensors
    x = jnp.random.rand(batch_size, in_channels, D, H, W)
    add_input = jnp.random.rand(batch_size, out_channels, D*stride, H*stride, W*stride)
    return [x, add_input]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]