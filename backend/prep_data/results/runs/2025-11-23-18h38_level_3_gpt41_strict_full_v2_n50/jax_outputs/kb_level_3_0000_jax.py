import jax
import jax.numpy as jnp
from flax import linen as nn

class Bottleneck(nn.Module):
    in_channels: int
    out_channels: int
    stride: int = 1
    downsample: nn.Module = None

    expansion: int = 4

    @nn.compact
    def __call__(self, x, train=True):
        identity = x

        out = nn.Conv(features=self.out_channels, kernel_size=(1,1), strides=(1,1), use_bias=False)(x)
        out = nn.BatchNorm(use_running_average=not train)(out)
        out = nn.relu(out)

        out = nn.Conv(features=self.out_channels, kernel_size=(3,3), strides=(self.stride, self.stride), padding='SAME', use_bias=False)(out)
        out = nn.BatchNorm(use_running_average=not train)(out)
        out = nn.relu(out)

        out = nn.Conv(features=self.out_channels * self.expansion, kernel_size=(1,1), strides=(1,1), use_bias=False)(out)
        out = nn.BatchNorm(use_running_average=not train)(out)

        if self.downsample is not None:
            identity = self.downsample(identity, train=train)

        out = out + identity
        out = nn.relu(out)
        return out

class DownsampleLayer(nn.Module):
    in_channels: int
    out_channels: int
    stride: int

    @nn.compact
    def __call__(self, x, train=True):
        x = nn.Conv(features=self.out_channels, kernel_size=(1,1), strides=(self.stride, self.stride), use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        return x

class Sequential(nn.Module):
    layers: list

    def setup(self):
        self.layers_ = self.layers

    def __call__(self, x, train=True):
        for layer in self.layers_:
            x = layer(x, train=train)
        return x

class Model(nn.Module):
    layers_cfg: list
    num_classes: int = 1000

    def setup(self):
        self.in_channels = 64
        self.conv1 = nn.Conv(features=self.in_channels, kernel_size=(7,7), strides=(2,2), padding='SAME', use_bias=False)
        self.bn1 = nn.BatchNorm()
        self.maxpool = nn.max_pool
        self.relu = nn.relu

        self.layer1 = self._make_layer(64, self.layers_cfg[0])
        self.layer2 = self._make_layer(128, self.layers_cfg[1], stride=2)
        self.layer3 = self._make_layer(256, self.layers_cfg[2], stride=2)
        self.layer4 = self._make_layer(512, self.layers_cfg[3], stride=2)

        self.avgpool = lambda x: jnp.mean(x, axis=(2,3), keepdims=True)
        self.fc = nn.Dense(features=self.num_classes)

    def _make_layer(self, out_channels, blocks, stride=1):
        layers = []
        expansion = Bottleneck.expansion
        downsample = None
        if stride != 1 or self.in_channels != out_channels * expansion:
            downsample = DownsampleLayer(self.in_channels, out_channels * expansion, stride)
        layers.append(Bottleneck(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_channels, out_channels))
        return Sequential(layers)

    def __call__(self, x, train=True):
        x = self.conv1(x)
        x = self.bn1(x, use_running_average=not train)
        x = self.relu(x)
        x = self.maxpool(x, window_shape=(3,3), strides=(2,2), padding='SAME')

        x = self.layer1(x, train=train)
        x = self.layer2(x, train=train)
        x = self.layer3(x, train=train)
        x = self.layer4(x, train=train)

        x = self.avgpool(x)
        x = x.reshape((x.shape[0], -1))
        x = self.fc(x)
        return x

# Test code
batch_size = 10
height = 224
width = 224
layers = [3, 4, 23, 3]
num_classes = 1000

def get_inputs():
    return [jnp.ones((batch_size, 3, height, width), dtype=jnp.float32)]

def get_init_inputs():
    return [layers, num_classes]