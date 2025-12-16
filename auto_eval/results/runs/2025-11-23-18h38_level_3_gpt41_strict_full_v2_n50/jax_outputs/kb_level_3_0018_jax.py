import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    input_channels: int
    stages: int
    block_widths: list
    output_classes: int

    @nn.compact
    def __call__(self, x):
        current_channels = self.input_channels
        for i in range(self.stages):
            x = self._make_stage(current_channels, self.block_widths[i])(x)
            current_channels = self.block_widths[i]
        # Global Average Pooling over spatial dimensions (H, W)
        x = jnp.mean(x, axis=(2, 3))
        x = nn.Dense(self.output_classes)(x)
        return x

    def _make_stage(self, in_channels, out_channels):
        # Returns a Flax module that applies the stage
        return StageBlock(in_channels, out_channels)

class StageBlock(nn.Module):
    in_channels: int
    out_channels: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(self.out_channels, kernel_size=(3,3), padding='SAME', use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = nn.relu(x)
        x = nn.Conv(self.out_channels, kernel_size=(3,3), padding='SAME', use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')
        return x

# Test code for the RegNet model
batch_size = 8
input_channels = 3
image_height, image_width = 224, 224
stages = 3
block_widths = [64, 128, 256]
output_classes = 10

def get_inputs():
    """Generates random input tensor of shape (batch_size, input_channels, height, width)"""
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, input_channels, image_height, image_width))
    return [x]

def get_init_inputs():
    """Initializes model parameters"""
    return [input_channels, stages, block_widths, output_classes]