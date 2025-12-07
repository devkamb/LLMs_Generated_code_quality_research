import jax
import jax.numpy as jnp
from flax import linen as nn

def channel_shuffle(x, groups):
    # x: (batch, channels, height, width)
    batch_size, channels, height, width = x.shape
    channels_per_group = channels // groups
    # Reshape
    x = x.reshape(batch_size, groups, channels_per_group, height, width)
    # Transpose group and channel dims
    x = jnp.transpose(x, (0, 2, 1, 3, 4))
    # Flatten
    x = x.reshape(batch_size, channels, height, width)
    return x

class ChannelShuffle(nn.Module):
    groups: int

    @nn.compact
    def __call__(self, x):
        return channel_shuffle(x, self.groups)

class ShuffleNetUnit(nn.Module):
    in_channels: int
    out_channels: int
    groups: int = 3

    @nn.compact
    def __call__(self, x, *, train=True):
        assert self.out_channels % 4 == 0
        mid_channels = self.out_channels // 4

        # First 1x1 group convolution
        conv1 = nn.Conv(
            features=mid_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            use_bias=False,
            feature_group_count=self.groups,
            name='conv1'
        )
        bn1 = nn.BatchNorm(use_running_average=not train, name='bn1')
        out = conv1(x)
        out = bn1(out)
        out = nn.relu(out)

        # Depthwise 3x3 convolution
        conv2 = nn.Conv(
            features=mid_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding='SAME',
            use_bias=False,
            feature_group_count=mid_channels,
            name='conv2'
        )
        bn2 = nn.BatchNorm(use_running_average=not train, name='bn2')
        out = conv2(out)
        out = bn2(out)

        # Shuffle operation
        out = ChannelShuffle(self.groups)(out)

        # Second 1x1 group convolution
        conv3 = nn.Conv(
            features=self.out_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            use_bias=False,
            feature_group_count=self.groups,
            name='conv3'
        )
        bn3 = nn.BatchNorm(use_running_average=not train, name='bn3')
        out = conv3(out)
        out = bn3(out)
        out = nn.relu(out)

        # Shortcut connection
        if self.in_channels == self.out_channels:
            shortcut = x
        else:
            shortcut = nn.Conv(
                features=self.out_channels,
                kernel_size=(1, 1),
                strides=(1, 1),
                padding='VALID',
                use_bias=False,
                name='shortcut_conv'
            )(x)
            shortcut = nn.BatchNorm(use_running_average=not train, name='shortcut_bn')(shortcut)

        out = out + shortcut
        return out

class Sequential(nn.Module):
    layers: list

    def setup(self):
        self._layers = [layer for layer in self.layers]

    def __call__(self, x, *, train=True):
        for layer in self._layers:
            # If the layer is a Flax module, call with train if possible
            if hasattr(layer, '__call__'):
                try:
                    x = layer(x, train=train)
                except TypeError:
                    x = layer(x)
            else:
                x = layer(x)
        return x

class Model(nn.Module):
    num_classes: int = 1000
    groups: int = 3
    stages_repeats: list = (3, 7, 3)
    stages_out_channels: list = (24, 240, 480, 960)

    @nn.compact
    def __call__(self, x, *, train=True):
        # Initial conv
        x = nn.Conv(
            features=self.stages_out_channels[0],
            kernel_size=(3, 3),
            strides=(2, 2),
            padding='SAME',
            use_bias=False,
            name='conv1'
        )(x)
        x = nn.BatchNorm(use_running_average=not train, name='bn1')(x)
        x = nn.relu(x)
        x = nn.max_pool(
            x,
            window_shape=(3, 3),
            strides=(2, 2),
            padding='SAME'
        )

        # Stages
        x = self._make_stage(
            self.stages_out_channels[0],
            self.stages_out_channels[1],
            self.stages_repeats[0],
            self.groups,
            name='stage2'
        )(x, train=train)
        x = self._make_stage(
            self.stages_out_channels[1],
            self.stages_out_channels[2],
            self.stages_repeats[1],
            self.groups,
            name='stage3'
        )(x, train=train)
        x = self._make_stage(
            self.stages_out_channels[2],
            self.stages_out_channels[3],
            self.stages_repeats[2],
            self.groups,
            name='stage4'
        )(x, train=train)

        # Final conv
        x = nn.Conv(
            features=1024,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            use_bias=False,
            name='conv5'
        )(x)
        x = nn.BatchNorm(use_running_average=not train, name='bn5')(x)
        x = nn.relu(x)

        # Global average pooling
        x = jnp.mean(x, axis=(2, 3), keepdims=True)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(features=self.num_classes, name='fc')(x)
        return x

    def _make_stage(self, in_channels, out_channels, repeats, groups, name=None):
        layers = []
        layers.append(ShuffleNetUnit(in_channels, out_channels, groups))
        for _ in range(1, repeats):
            layers.append(ShuffleNetUnit(out_channels, out_channels, groups))
        return Sequential(layers=layers, name=name)

# Test code
batch_size = 10
input_channels = 3
height = 224
width = 224
num_classes = 1000

def get_inputs():
    return [jnp.random.rand(batch_size, input_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [num_classes]