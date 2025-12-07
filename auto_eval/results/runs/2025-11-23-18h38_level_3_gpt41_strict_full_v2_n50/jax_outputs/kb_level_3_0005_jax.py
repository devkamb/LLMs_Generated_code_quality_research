import jax
import jax.numpy as jnp
from flax import linen as nn

class DenseBlock(nn.Module):
    num_layers: int
    num_input_features: int
    growth_rate: int

    @nn.compact
    def __call__(self, x):
        features = [x]
        for i in range(self.num_layers):
            in_features = self.num_input_features + i * self.growth_rate
            # BatchNorm + ReLU + Conv2D + Dropout
            y = nn.BatchNorm(use_running_average=False, axis=1)(x)
            y = nn.relu(y)
            y = nn.Conv(self.growth_rate, kernel_size=(3,3), padding='SAME', use_bias=False, feature_group_count=1)(y)
            y = nn.Dropout(0.0, deterministic=True)(y)
            features.append(y)
            x = jnp.concatenate(features, axis=1)
        return x

class TransitionLayer(nn.Module):
    num_input_features: int
    num_output_features: int

    @nn.compact
    def __call__(self, x):
        x = nn.BatchNorm(use_running_average=False, axis=1)(x)
        x = nn.relu(x)
        x = nn.Conv(self.num_output_features, kernel_size=(1,1), use_bias=False)(x)
        # AvgPool2d(kernel_size=2, stride=2)
        x = nn.avg_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')
        return x

class Model(nn.Module):
    growth_rate: int = 32
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x, train: bool = False):
        # Initial convolution and pooling
        x = nn.Conv(64, kernel_size=(7,7), strides=(2,2), padding='SAME', use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=not train, axis=1)(x)
        x = nn.relu(x)
        # MaxPool2d(kernel_size=3, stride=2, padding=1)
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')

        num_features = 64
        block_layers = [6, 12, 24, 16]  # DenseNet121

        dense_blocks = []
        transition_layers = []
        for i, num_layers in enumerate(block_layers):
            dense_blocks.append(
                DenseBlock(num_layers=num_layers, num_input_features=num_features, growth_rate=self.growth_rate)
            )
            num_features = num_features + num_layers * self.growth_rate
            if i != len(block_layers) - 1:
                transition_layers.append(
                    TransitionLayer(num_input_features=num_features, num_output_features=num_features // 2)
                )
                num_features = num_features // 2

        # Sequentially apply dense blocks and transition layers
        for i, block in enumerate(dense_blocks):
            x = block(x)
            if i != len(dense_blocks) - 1:
                x = transition_layers[i](x)

        x = nn.BatchNorm(use_running_average=not train, axis=1)(x)
        x = nn.relu(x)
        # Adaptive avg pool to (1,1)
        x = jnp.mean(x, axis=(2,3), keepdims=True)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(self.num_classes)(x)
        return x

# Testing the DenseNet121 model
batch_size = 10
num_classes = 10
height, width = 224, 224  # Standard input size for DenseNet

def get_inputs():
    return [jnp.random.rand(batch_size, 3, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [32, num_classes]