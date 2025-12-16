import jax
import jax.numpy as jnp
from flax import linen as nn

class ConvTranspose3D(nn.Module):
    features: int
    kernel_size: tuple
    strides: tuple = (1, 1, 1)
    padding: tuple = (0, 0, 0)
    output_padding: tuple = (0, 0, 0)
    use_bias: bool = True

    @nn.compact
    def __call__(self, x):
        # x: (N, C, D, H, W) -> (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        kernel = self.param(
            'kernel',
            nn.initializers.lecun_normal(),
            self.kernel_size + (self.features, x.shape[-1])
        )
        bias = self.param(
            'bias',
            nn.initializers.zeros,
            (self.features,)
        ) if self.use_bias else None

        # Calculate output spatial shape
        d, h, w = x.shape[1:4]
        sd, sh, sw = self.strides
        pd, ph, pw = self.padding
        opd, oph, opw = self.output_padding
        kd, kh, kw = self.kernel_size

        out_d = (d - 1) * sd - 2 * pd + kd + opd
        out_h = (h - 1) * sh - 2 * ph + kh + oph
        out_w = (w - 1) * sw - 2 * pw + kw + opw
        output_shape = (x.shape[0], out_d, out_h, out_w, self.features)

        x = jax.lax.conv_transpose(
            x,
            kernel,
            strides=self.strides,
            padding=self.padding,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
            transpose_kernel=True,
            output_shape=output_shape
        )
        if self.use_bias:
            x = x + bias
        # Back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

class LayerNorm(nn.Module):
    norm_shape: tuple

    @nn.compact
    def __call__(self, x):
        # x: (N, C, D, H, W)
        # norm_shape is (C,)
        return nn.LayerNorm(axis=1, epsilon=1e-5, use_bias=True, use_scale=True)(x)

class AvgPool3D(nn.Module):
    kernel_size: tuple

    @nn.compact
    def __call__(self, x):
        # x: (N, C, D, H, W)
        kD, kH, kW = self.kernel_size
        # Pool over D, H, W (axes 2, 3, 4)
        return nn.avg_pool(
            x,
            window_shape=(1, 1, kD, kH, kW),
            strides=(1, 1, kD, kH, kW),
            padding='VALID'
        )

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: tuple
    stride: tuple
    padding: tuple
    output_padding: tuple
    sum_weight: float
    norm_shape: tuple
    pool_kernel_size: tuple

    def setup(self):
        self.conv_transpose = ConvTranspose3D(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self.padding,
            output_padding=self.output_padding
        )
        self.sum_weight_param = self.param('sum_weight', lambda key: jnp.array(self.sum_weight, dtype=jnp.float32))
        self.norm = LayerNorm(norm_shape=self.norm_shape)
        self.avg_pool = AvgPool3D(kernel_size=self.pool_kernel_size)
        self.gelu = nn.gelu

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x + self.sum_weight_param
        x = self.norm(x)
        x = self.avg_pool(x)
        x = self.gelu(x)
        return x

batch_size = 32
in_channels = 32
out_channels = 64
depth, height, width = 16, 32, 32
kernel_size = (3, 3, 3)
stride = (2, 2, 2)
padding = (1, 1, 1)
output_padding = (1, 1, 1)
sum_weight = 1.0
norm_shape = (out_channels,)
pool_kernel_size = (2, 2, 2)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size]