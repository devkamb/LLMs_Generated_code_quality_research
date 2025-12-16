import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Any, Callable, Sequence

def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

class ReLU6(nn.Module):
    @nn.compact
    def __call__(self, x):
        return jnp.clip(x, 0, 6)

class ConvBNReLU(nn.Module):
    out_channels: int
    kernel_size: int
    stride: int
    groups: int = 1

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding='SAME',
            use_bias=False,
            feature_group_count=self.groups,
        )(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = ReLU6()(x)
        return x

class InvertedResidual(nn.Module):
    inp: int
    oup: int
    stride: int
    expand_ratio: int

    @nn.compact
    def __call__(self, x):
        hidden_dim = int(self.inp * self.expand_ratio)
        use_res_connect = self.stride == 1 and self.inp == self.oup

        out = x
        if self.expand_ratio != 1:
            out = ConvBNReLU(
                out_channels=hidden_dim,
                kernel_size=1,
                stride=1
            )(out)
        # Depthwise
        out = ConvBNReLU(
            out_channels=hidden_dim,
            kernel_size=3,
            stride=self.stride,
            groups=hidden_dim
        )(out)
        # Pointwise linear
        out = nn.Conv(
            features=self.oup,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            use_bias=False
        )(out)
        out = nn.BatchNorm(use_running_average=False)(out)
        if use_res_connect:
            return x + out
        else:
            return out

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x):
        input_channel = 32
        last_channel = 1280
        inverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        # First layer
        x = nn.Conv(
            features=input_channel,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding='SAME',
            use_bias=False
        )(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = ReLU6()(x)

        # Inverted residual blocks
        in_c = input_channel
        for t, c, n, s in inverted_residual_setting:
            out_c = _make_divisible(c, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                x = InvertedResidual(
                    inp=in_c,
                    oup=out_c,
                    stride=stride,
                    expand_ratio=t
                )(x)
                in_c = out_c

        # Last several layers
        x = nn.Conv(
            features=last_channel,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            use_bias=False
        )(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = ReLU6()(x)

        # Global average pooling
        x = jnp.mean(x, axis=(1, 2), keepdims=True)
        x = x.reshape((x.shape[0], -1))

        # Classifier
        x = nn.Dropout(rate=0.0, deterministic=False)(x)
        x = nn.Dense(features=self.num_classes)(x)
        return x

# Test code
batch_size = 10
num_classes = 1000

def get_inputs():
    return [jnp.ones((batch_size, 224, 224, 3), dtype=jnp.float32)]

def get_init_inputs():
    return [num_classes]

# Example usage:
# model = Model(num_classes=num_classes)
# rng = jax.random.PRNGKey(0)
# variables = model.init(rng, jnp.ones((batch_size, 224, 224, 3)))
# out = model.apply(variables, jnp.ones((batch_size, 224, 224, 3)))