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
            new_feature = self._make_layer(in_features, self.growth_rate)(x)
            features.append(new_feature)
            x = jnp.concatenate(features, axis=1)
        return x

    def _make_layer(self, in_features, growth_rate):
        return nn.Sequential([
            nn.BatchNorm(use_running_average=False, axis=1),
            nn.relu,
            nn.Conv(features=growth_rate, kernel_size=(3,3), padding='SAME', use_bias=False),
            nn.Dropout(rate=0.0, deterministic=True)
        ])

class TransitionLayer(nn.Module):
    num_input_features: int
    num_output_features: int

    @nn.compact
    def __call__(self, x):
        x = nn.BatchNorm(use_running_average=False, axis=1)(x)
        x = nn.relu(x)
        x = nn.Conv(features=self.num_output_features, kernel_size=(1,1), use_bias=False)(x)
        x = nn.avg_pool(x, window_shape=(2,2), strides=(2,2), padding='VALID')
        return x

class Model(nn.Module):
    growth_rate: int = 32
    num_classes: int = 1000

    @nn.compact
    def __call__(self, x):
        # Initial convolution and pooling
        x = nn.Conv(features=64, kernel_size=(7,7), strides=(2,2), padding='SAME', use_bias=False)(x)
        x = nn.BatchNorm(use_running_average=False, axis=1)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3,3), strides=(2,2), padding='SAME')

        num_features = 64
        block_layers = [6, 12, 48, 32]
        dense_blocks = []
        transition_layers = []

        for i, num_layers in enumerate(block_layers):
            x = DenseBlock(num_layers=num_layers, num_input_features=num_features, growth_rate=self.growth_rate)(x)
            num_features = num_features + num_layers * self.growth_rate
            if i != len(block_layers) - 1:
                x = TransitionLayer(num_input_features=num_features, num_output_features=num_features // 2)(x)
                num_features = num_features // 2

        x = nn.BatchNorm(use_running_average=False, axis=1)(x)
        x = nn.relu(x)
        # Adaptive avg pool to (1,1)
        x = jnp.mean(x, axis=(2,3), keepdims=True)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(features=self.num_classes)(x)
        return x

# Testing the DenseNet201 model
batch_size = 10
num_classes = 10
height, width = 224, 224

def get_inputs():
    return [jnp.random.rand(batch_size, 3, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [32, num_classes]