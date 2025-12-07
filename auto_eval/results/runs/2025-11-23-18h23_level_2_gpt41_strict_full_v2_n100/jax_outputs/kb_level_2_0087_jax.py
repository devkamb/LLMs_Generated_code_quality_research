import jax
import jax.numpy as jnp
from flax import linen as nn

class ConvTranspose3d(nn.Module):
    features: int
    kernel_size: int
    strides: int
    padding: int
    output_padding: int

    @nn.compact
    def __call__(self, x):
        # x: (N, C, D, H, W) -> (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        kernel_shape = (self.kernel_size, self.kernel_size, self.kernel_size)
        strides = (self.strides, self.strides, self.strides)
        # Flax ConvTranspose expects NHWDC, so we use dimension_numbers accordingly
        conv = nn.ConvTranspose(
            features=self.features,
            kernel_size=kernel_shape,
            strides=strides,
            padding=[(self.padding, self.padding)]*3,
            kernel_init=nn.initializers.lecun_normal(),
            use_bias=True,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
        )
        x = conv(x)
        # Output padding: manually pad if needed
        if self.output_padding > 0:
            pad = [(0, 0)]
            for _ in range(3):
                pad.append((0, self.output_padding))
            pad.append((0, 0))
            x = jnp.pad(x, pad)
        # Back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

class MaxPool3d(nn.Module):
    kernel_size: int
    stride: int
    padding: int

    @nn.compact
    def __call__(self, x):
        # x: (N, C, D, H, W)
        window_shape = (1, 1, self.kernel_size, self.kernel_size, self.kernel_size)
        strides = (1, 1, self.stride, self.stride, self.stride)
        pad = [(0, 0), (0, 0)]
        for _ in range(3):
            pad.append((self.padding, self.padding))
        x = jax.lax.reduce_window(
            x,
            -jnp.inf,
            jax.lax.max,
            window_shape,
            strides,
            pad
        )
        return x

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    pool_kernel_size: int
    pool_stride: int
    pool_padding: int

    def setup(self):
        self.conv_transpose = ConvTranspose3d(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self.padding,
            output_padding=self.output_padding
        )
        self.max_pool = MaxPool3d(
            kernel_size=self.pool_kernel_size,
            stride=self.pool_stride,
            padding=self.pool_padding
        )
        self.subtract = self.param(
            'subtract',
            nn.initializers.normal(),
            (self.out_channels,)
        )

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        # Softmax across channels (axis=1)
        x = jax.nn.softmax(x, axis=1)
        # Subtract across channels
        x = x - self.subtract.reshape((1, -1, 1, 1, 1))
        # Swish activation
        x = jax.nn.sigmoid(x) * x
        # Max across channels (axis=1)
        x = jnp.max(x, axis=1)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
pool_kernel_size = 2
pool_stride = 2
pool_padding = 0

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key,
        (batch_size, in_channels, depth, height, width),
        minval=0.0,
        maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding]