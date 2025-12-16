import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    stride: int = 1
    expansion: int = 1

    @nn.compact
    def __call__(self, x):
        # First conv-bn-relu
        out = nn.Conv(
            features=self.out_channels,
            kernel_size=(3, 3),
            strides=(self.stride, self.stride),
            padding='SAME',
            use_bias=False,
            name='conv1'
        )(x)
        out = nn.BatchNorm(use_running_average=False, name='bn1')(out)
        out = nn.relu(out)

        # Second conv-bn
        out = nn.Conv(
            features=self.out_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding='SAME',
            use_bias=False,
            name='conv2'
        )(out)
        out = nn.BatchNorm(use_running_average=False, name='bn2')(out)

        # Downsample path
        identity = x
        identity = nn.Conv(
            features=self.out_channels * self.expansion,
            kernel_size=(1, 1),
            strides=(self.stride, self.stride),
            padding='SAME',
            use_bias=False,
            name='downsample_conv'
        )(identity)
        identity = nn.BatchNorm(use_running_average=False, name='downsample_bn')(identity)

        out = out + identity
        out = nn.relu(out)
        return out

# Test code
in_channels = 3
out_channels = 64
stride = 1
batch_size = 10
num_classes = 1000

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, 224, 224).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, stride]