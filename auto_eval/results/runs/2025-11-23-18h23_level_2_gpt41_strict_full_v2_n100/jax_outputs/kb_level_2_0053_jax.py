import jax
import jax.numpy as jnp
from flax import linen as nn

class ConvTranspose3d(nn.Module):
    features: int
    kernel_size: int
    strides: int
    padding: int

    @nn.compact
    def __call__(self, x):
        # x: (batch, in_channels, D, H, W)
        # Flax expects (batch, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        kernel_shape = (self.kernel_size, self.kernel_size, self.kernel_size)
        x = nn.ConvTranspose(
            features=self.features,
            kernel_size=kernel_shape,
            strides=(self.strides, self.strides, self.strides),
            padding=[(self.padding, self.padding)] * 3,
            feature_group_count=1,
            use_bias=True,
            dtype=jnp.float32,
            name="conv_transpose3d"
        )(x)
        # Back to (batch, channels, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    bias_shape: tuple

    def setup(self):
        self.conv_transpose = ConvTranspose3d(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self.padding
        )
        self.bias = self.param('bias', nn.initializers.normal(), self.bias_shape)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)
        x = x * jax.nn.sigmoid(x + 3) / 6
        x = x - self.bias
        x = jnp.clip(x, a_min=-1, a_max=1)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
bias_shape = (1, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]