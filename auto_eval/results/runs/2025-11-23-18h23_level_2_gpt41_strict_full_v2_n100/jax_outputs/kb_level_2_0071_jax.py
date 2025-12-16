import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, applies LeakyReLU, multiplies by a learnable parameter, 
    applies LeakyReLU again, and performs a max pooling operation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    multiplier_shape: tuple

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute
        # PyTorch: (N, C, D, H, W) -> Flax: (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=True,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
        )
        x = conv_transpose(x)
        # Output padding is not directly supported in Flax, so we manually pad if needed
        if self.output_padding != 0:
            pad = self.output_padding
            x = jnp.pad(
                x,
                ((0, 0), (0, pad), (0, pad), (0, pad), (0, 0)),
                mode='constant'
            )
        x = nn.leaky_relu(x, negative_slope=0.2)
        multiplier = self.param('multiplier', nn.initializers.normal(), self.multiplier_shape)
        # multiplier shape: (out_channels, 1, 1, 1) (PyTorch: C,1,1,1)
        # Flax: (1,1,1,C) for broadcasting over NDHWC
        multiplier = jnp.reshape(multiplier, (1, 1, 1, 1, self.out_channels))
        x = x * multiplier
        x = nn.leaky_relu(x, negative_slope=0.2)
        # MaxPool3d: kernel_size=2, stride=2, padding=0
        x = nn.max_pool(x, window_shape=(2, 2, 2), strides=(2, 2, 2), padding='VALID')
        # Back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 16
in_channels = 16
out_channels = 32
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
multiplier_shape = (out_channels, 1, 1, 1)

def get_inputs():
    # Return a list with a single input array, shape (batch_size, in_channels, depth, height, width)
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape]

# Example usage:
if __name__ == "__main__":
    import numpy as np
    key1, key2 = jax.random.split(jax.random.PRNGKey(0), 2)
    model = Model(*get_init_inputs())
    x = get_inputs()[0]
    variables = model.init(key1, x)
    y = model.apply(variables, x)
    print("Output shape:", y.shape)