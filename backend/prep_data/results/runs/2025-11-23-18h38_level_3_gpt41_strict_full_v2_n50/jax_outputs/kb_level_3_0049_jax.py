import jax
import jax.numpy as jnp
from flax import linen as nn

class BasicBlock(nn.Module):
    in_channels: int
    out_channels: int
    stride: int = 1
    use_downsample: bool = False

    @nn.compact
    def __call__(self, x, *, train: bool):
        identity = x

        out = nn.Conv(
            features=self.out_channels,
            kernel_size=(3, 3),
            strides=(self.stride, self.stride),
            padding='SAME',
            use_bias=False,
            name='conv1'
        )(x)
        out = nn.BatchNorm(use_running_average=not train, name='bn1')(out)
        out = nn.relu(out)

        out = nn.Conv(
            features=self.out_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding='SAME',
            use_bias=False,
            name='conv2'
        )(out)
        out = nn.BatchNorm(use_running_average=not train, name='bn2')(out)

        if self.use_downsample:
            identity = nn.Conv(
                features=self.out_channels,
                kernel_size=(1, 1),
                strides=(self.stride, self.stride),
                padding='SAME',
                use_bias=False,
                name='downsample_conv'
            )(x)
            identity = nn.BatchNorm(use_running_average=not train, name='downsample_bn')(identity)

        out = out + identity
        out = nn.relu(out)
        return out

def make_layer(block, in_channels, out_channels, blocks, stride, train):
    layers = []
    use_downsample = stride != 1 or in_channels != out_channels
    layers.append(block(in_channels=in_channels, out_channels=out_channels, stride=stride, use_downsample=use_downsample))
    for _ in range(1, blocks):
        layers.append(block(in_channels=out_channels, out_channels=out_channels, stride=1, use_downsample=False))
    return layers

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, *, train: bool = True):
        # Input shape: (batch, 3, H, W)
        # Flax expects (batch, H, W, C), so we need to transpose
        x = jnp.transpose(x, (0, 2, 3, 1))

        x = nn.Conv(
            features=64,
            kernel_size=(7, 7),
            strides=(2, 2),
            padding='SAME',
            use_bias=False,
            name='conv1'
        )(x)
        x = nn.BatchNorm(use_running_average=not train, name='bn1')(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding='SAME')

        # Layers
        layers1 = make_layer(BasicBlock, 64, 64, 2, stride=1, train=train)
        for i, block in enumerate(layers1):
            x = block(x, train=train)

        layers2 = make_layer(BasicBlock, 64, 128, 2, stride=2, train=train)
        for i, block in enumerate(layers2):
            x = block(x, train=train)

        layers3 = make_layer(BasicBlock, 128, 256, 2, stride=2, train=train)
        for i, block in enumerate(layers3):
            x = block(x, train=train)

        layers4 = make_layer(BasicBlock, 256, 512, 2, stride=2, train=train)
        for i, block in enumerate(layers4):
            x = block(x, train=train)

        # AdaptiveAvgPool2d((1, 1))
        x = jnp.mean(x, axis=(1, 2), keepdims=True)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(features=self.num_classes, name='fc')(x)
        return x

# Test code
batch_size = 2
num_classes = 1000
input_shape = (batch_size, 3, 224, 224)

def get_inputs():
    return [jnp.random.rand(*input_shape).astype(jnp.float32)]

def get_init_inputs():
    return [num_classes]

# Example usage:
if __name__ == "__main__":
    model = Model(num_classes=num_classes)
    rng = jax.random.PRNGKey(0)
    x = get_inputs()[0]
    variables = model.init(rng, x, train=True)
    y = model.apply(variables, x, train=True)
    print("Output shape:", y.shape)