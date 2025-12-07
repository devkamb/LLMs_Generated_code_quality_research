import jax
import jax.numpy as jnp
from flax import linen as nn

class SqueezeExcite(nn.Module):
    in_channels: int
    se_ratio: float = 0.25

    @nn.compact
    def __call__(self, x):
        # x: (batch, H, W, C)
        channels = self.in_channels
        reduced_channels = max(1, int(channels * self.se_ratio))
        # Squeeze: global average pooling
        se = jnp.mean(x, axis=(1, 2), keepdims=True)
        se = nn.Conv(features=reduced_channels, kernel_size=(1, 1), strides=(1, 1), use_bias=False)(se)
        se = nn.relu(se)
        se = nn.Conv(features=channels, kernel_size=(1, 1), strides=(1, 1), use_bias=False)(se)
        se = nn.sigmoid(se)
        return x * se

class MBConvBlock(nn.Module):
    in_channels: int
    out_channels: int
    stride: int
    expand_ratio: int

    @nn.compact
    def __call__(self, x):
        # x: (batch, H, W, C)
        residual = x
        expanded_channels = self.in_channels * self.expand_ratio

        # Expansion phase
        if self.expand_ratio != 1:
            x = nn.Conv(features=expanded_channels, kernel_size=(1, 1), strides=(1, 1), use_bias=False)(x)
            x = nn.BatchNorm(use_running_average=False)(x)
            x = nn.relu(x)
        else:
            expanded_channels = self.in_channels

        # Depthwise convolution
        x = nn.Conv(
            features=expanded_channels,
            kernel_size=(3, 3),
            strides=(self.stride, self.stride),
            padding='SAME',
            feature_group_count=expanded_channels,
            use_bias=False
        )(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = nn.relu(x)

        # Squeeze and Excitation
        x = SqueezeExcite(expanded_channels)(x)

        # Output phase
        x = nn.Conv(features=self.out_channels, kernel_size=(1, 1), strides=(1, 1), use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False)(x)

        # Residual connection if possible
        if self.stride == 1 and self.in_channels == self.out_channels:
            x = x + residual
        return x

class AdaptiveAvgPool2d(nn.Module):
    output_size: tuple

    @nn.compact
    def __call__(self, x):
        # x: (batch, H, W, C)
        return jnp.mean(x, axis=(1, 2), keepdims=True)

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x):
        # x: (batch, 3, 224, 224)
        # Flax expects (batch, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 1))

        # Stem
        x = nn.Conv(features=32, kernel_size=(3, 3), strides=(2, 2), padding='SAME', use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = nn.relu(x)

        # MBConv blocks
        x = MBConvBlock(32, 96, stride=1, expand_ratio=3)(x)
        x = MBConvBlock(96, 144, stride=2, expand_ratio=6)(x)
        x = MBConvBlock(144, 192, stride=2, expand_ratio=6)(x)
        x = MBConvBlock(192, 288, stride=2, expand_ratio=6)(x)
        x = MBConvBlock(288, 384, stride=1, expand_ratio=6)(x)

        # Final layers
        x = nn.Conv(features=1408, kernel_size=(1, 1), strides=(1, 1), use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = nn.relu(x)
        x = AdaptiveAvgPool2d((1, 1))(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(features=self.num_classes)(x)
        return x

# Test code
batch_size = 2
num_classes = 1000

def get_inputs():
    return [jnp.random.rand(batch_size, 3, 224, 224).astype(jnp.float32)]

def get_init_inputs():
    return [num_classes]