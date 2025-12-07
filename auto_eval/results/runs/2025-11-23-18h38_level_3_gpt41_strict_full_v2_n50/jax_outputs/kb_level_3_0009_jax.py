import jax
import jax.numpy as jnp
from flax import linen as nn

class ConvBN(nn.Module):
    inp: int
    oup: int
    stride: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(features=self.oup, kernel_size=(3,3), strides=(self.stride, self.stride), padding='SAME', use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False, momentum=0.9, epsilon=1e-5)(x)
        x = nn.relu(x)
        return x

class ConvDW(nn.Module):
    inp: int
    oup: int
    stride: int

    @nn.compact
    def __call__(self, x):
        # Depthwise conv
        x = nn.Conv(features=self.inp, kernel_size=(3,3), strides=(self.stride, self.stride), padding='SAME', feature_group_count=self.inp, use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False, momentum=0.9, epsilon=1e-5)(x)
        x = nn.relu(x)
        # Pointwise conv
        x = nn.Conv(features=self.oup, kernel_size=(1,1), strides=(1,1), padding='VALID', use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False, momentum=0.9, epsilon=1e-5)(x)
        x = nn.relu(x)
        return x

class Model(nn.Module):
    num_classes: int = 1000
    input_channels: int = 3
    alpha: float = 1.0

    @nn.compact
    def __call__(self, x, train=True):
        def ch(v):
            return int(v * self.alpha)

        x = ConvBN(self.input_channels, ch(32), 2)(x)
        x = ConvDW(ch(32), ch(64), 1)(x)
        x = ConvDW(ch(64), ch(128), 2)(x)
        x = ConvDW(ch(128), ch(128), 1)(x)
        x = ConvDW(ch(128), ch(256), 2)(x)
        x = ConvDW(ch(256), ch(256), 1)(x)
        x = ConvDW(ch(256), ch(512), 2)(x)
        x = ConvDW(ch(512), ch(512), 1)(x)
        x = ConvDW(ch(512), ch(512), 1)(x)
        x = ConvDW(ch(512), ch(512), 1)(x)
        x = ConvDW(ch(512), ch(512), 1)(x)
        x = ConvDW(ch(512), ch(512), 1)(x)
        x = ConvDW(ch(512), ch(1024), 2)(x)
        x = ConvDW(ch(1024), ch(1024), 1)(x)
        # AvgPool2d(7) in PyTorch is global average pooling for 224x224 input
        # After all the strides, the feature map is 7x7, so pool over all
        x = jnp.mean(x, axis=(2,3), keepdims=False)
        x = nn.Dense(features=self.num_classes)(x)
        return x

# Test code
batch_size = 10
input_channels = 3
height = 224
width = 224
num_classes = 1000
alpha = 1.0

def get_inputs():
    # Flax expects NHWC by default, but we keep NCHW for direct mapping
    # We'll transpose to NHWC for Flax
    x = jnp.random.rand(batch_size, input_channels, height, width).astype(jnp.float32)
    x = jnp.transpose(x, (0,2,3,1))  # NCHW -> NHWC
    return [x]

def get_init_inputs():
    return [num_classes, input_channels, alpha]