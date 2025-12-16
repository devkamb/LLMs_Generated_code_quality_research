import jax
import jax.numpy as jnp
from flax import linen as nn

class ReLU6(nn.Module):
    @nn.compact
    def __call__(self, x):
        return jnp.clip(x, 0, 6)

class MBConvBlock(nn.Module):
    in_channels: int
    out_channels: int
    stride: int
    expand_ratio: int

    @nn.compact
    def __call__(self, x, train=True):
        hidden_dim = int(round(self.in_channels * self.expand_ratio))
        # Expansion phase
        x1 = nn.Conv(features=hidden_dim, kernel_size=(1,1), strides=(1,1), use_bias=False, padding='VALID')(x)
        x1 = nn.BatchNorm(use_running_average=not train)(x1)
        x1 = ReLU6()(x1)
        # Depthwise conv
        x1 = nn.Conv(features=hidden_dim, kernel_size=(3,3), strides=(self.stride, self.stride), 
                     use_bias=False, padding='SAME', feature_group_count=hidden_dim)(x1)
        x1 = nn.BatchNorm(use_running_average=not train)(x1)
        x1 = ReLU6()(x1)
        # Projection
        x1 = nn.Conv(features=self.out_channels, kernel_size=(1,1), strides=(1,1), use_bias=False, padding='VALID')(x1)
        x1 = nn.BatchNorm(use_running_average=not train)(x1)
        return x1

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, train=True):
        # Initial conv
        x = nn.Conv(features=32, kernel_size=(3,3), strides=(2,2), use_bias=False, padding='SAME')(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = nn.relu(x)
        # MBConv blocks
        x = MBConvBlock(32, 16, 1, 1)(x, train=train)
        x = MBConvBlock(16, 24, 2, 6)(x, train=train)
        x = MBConvBlock(24, 40, 2, 6)(x, train=train)
        x = MBConvBlock(40, 80, 2, 6)(x, train=train)
        x = MBConvBlock(80, 112, 1, 6)(x, train=train)
        x = MBConvBlock(112, 192, 2, 6)(x, train=train)
        x = MBConvBlock(192, 320, 1, 6)(x, train=train)
        # Final conv
        x = nn.Conv(features=1280, kernel_size=(1,1), strides=(1,1), use_bias=False, padding='VALID')(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = nn.relu(x)
        # Adaptive avg pool to (1,1)
        x = jnp.mean(x, axis=(2,3), keepdims=True)
        # Flatten
        x = x.reshape((x.shape[0], -1))
        # FC
        x = nn.Dense(features=self.num_classes)(x)
        return x

# Test code
batch_size = 10
input_shape = (3, 240, 240)
num_classes = 1000

def get_inputs():
    # JAX expects NHWC by default, but Flax Conv2D supports NCHW if input is NCHW
    # We'll keep NCHW to match PyTorch
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, *input_shape), dtype=jnp.float32)
    return [x]

def get_init_inputs():
    return [num_classes]