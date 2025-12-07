import jax
import jax.numpy as jnp
from flax import linen as nn

class FireModule(nn.Module):
    in_channels: int
    squeeze_channels: int
    expand1x1_channels: int
    expand3x3_channels: int

    @nn.compact
    def __call__(self, x):
        # Squeeze layer
        x = nn.Conv(self.squeeze_channels, kernel_size=(1,1), strides=(1,1), use_bias=True)(x)
        x = nn.relu(x)
        # Expand 1x1
        x1 = nn.Conv(self.expand1x1_channels, kernel_size=(1,1), strides=(1,1), use_bias=True)(x)
        x1 = nn.relu(x1)
        # Expand 3x3
        x3 = nn.Conv(self.expand3x3_channels, kernel_size=(3,3), strides=(1,1), padding='SAME', use_bias=True)(x)
        x3 = nn.relu(x3)
        # Concatenate along channel axis
        return jnp.concatenate([x1, x3], axis=1)

class Model(nn.Module):
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, train: bool = False):
        # Input shape: (batch, channels, height, width)
        # Flax expects (batch, height, width, channels), so we need to transpose
        x = jnp.transpose(x, (0,2,3,1))  # (N, H, W, C)

        # Conv1
        x = nn.Conv(96, kernel_size=(7,7), strides=(2,2), use_bias=True)(x)
        x = nn.relu(x)
        # MaxPool1
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')
        # Fire modules
        x = FireModule(96, 16, 64, 64)(x)
        x = FireModule(128, 16, 64, 64)(x)
        x = FireModule(128, 32, 128, 128)(x)
        # MaxPool2
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')
        x = FireModule(256, 32, 128, 128)(x)
        x = FireModule(256, 48, 192, 192)(x)
        x = FireModule(384, 48, 192, 192)(x)
        x = FireModule(384, 64, 256, 256)(x)
        # MaxPool3
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')
        x = FireModule(512, 64, 256, 256)(x)
        # Classifier
        x = nn.Dropout(rate=0.0, deterministic=not train)(x)
        x = nn.Conv(self.num_classes, kernel_size=(1,1), strides=(1,1), use_bias=True)(x)
        x = nn.relu(x)
        # AdaptiveAvgPool2d((1,1)) equivalent: mean over H and W
        x = jnp.mean(x, axis=(1,2), keepdims=True)
        # Flatten
        x = x.reshape((x.shape[0], -1))
        return x

# Test code
batch_size = 64
input_channels = 3
height = 512
width = 512
num_classes = 1000

def get_inputs():
    # Return a list with a single input array, shape (batch, channels, height, width)
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, input_channels, height, width))]

def get_init_inputs():
    return [num_classes]