import jax
import jax.numpy as jnp
from flax import linen as nn

class ChannelShuffle(nn.Module):
    groups: int

    @nn.compact
    def __call__(self, x):
        # x: (batch, channels, height, width)
        batch_size, channels, height, width = x.shape
        channels_per_group = channels // self.groups
        # Reshape to (batch, groups, channels_per_group, height, width)
        x = x.reshape((batch_size, self.groups, channels_per_group, height, width))
        # Transpose to (batch, channels_per_group, groups, height, width)
        x = jnp.transpose(x, (0, 2, 1, 3, 4))
        # Flatten back to (batch, channels, height, width)
        x = x.reshape((batch_size, channels, height, width))
        return x

class Model(nn.Module):
    in_channels: int
    out_channels: int
    groups: int = 3

    @nn.compact
    def __call__(self, x, train: bool = True):
        assert self.out_channels % 4 == 0
        mid_channels = self.out_channels // 4

        # First 1x1 group convolution
        conv1 = nn.Conv(
            features=mid_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            feature_group_count=self.groups,
            use_bias=False,
            name='conv1'
        )
        bn1 = nn.BatchNorm(use_running_average=not train, name='bn1')
        # Depthwise 3x3 convolution
        conv2 = nn.Conv(
            features=mid_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding='SAME',
            feature_group_count=mid_channels,
            use_bias=False,
            name='conv2'
        )
        bn2 = nn.BatchNorm(use_running_average=not train, name='bn2')
        # Second 1x1 group convolution
        conv3 = nn.Conv(
            features=self.out_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            feature_group_count=self.groups,
            use_bias=False,
            name='conv3'
        )
        bn3 = nn.BatchNorm(use_running_average=not train, name='bn3')
        shuffle = ChannelShuffle(self.groups)

        # Shortcut connection
        if self.in_channels == self.out_channels:
            def shortcut_fn(x, train):
                return x
        else:
            def shortcut_fn(x, train):
                y = nn.Conv(
                    features=self.out_channels,
                    kernel_size=(1, 1),
                    strides=(1, 1),
                    padding='VALID',
                    use_bias=False,
                    name='shortcut_conv'
                )(x)
                y = nn.BatchNorm(use_running_average=not train, name='shortcut_bn')(y)
                return y

        out = conv1(x)
        out = bn1(out)
        out = nn.relu(out)
        out = conv2(out)
        out = bn2(out)
        out = shuffle(out)
        out = conv3(out)
        out = bn3(out)
        out = nn.relu(out)
        out = out + shortcut_fn(x, train)
        return out

batch_size = 10
input_channels = 240
out_channels = 480
groups = 3
height = 224
width = 224
num_classes = 1000

def get_inputs():
    return [jnp.random.rand(batch_size, input_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [input_channels, out_channels, groups]