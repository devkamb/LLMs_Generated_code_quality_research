import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import List

class Model(nn.Module):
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
            nn.Conv(features=growth_rate, kernel_size=(3, 3), padding='SAME', use_bias=False),
            nn.Dropout(rate=0.0, deterministic=True)
        ])

batch_size = 10
num_layers = 6
num_input_features = 32
growth_rate = 32
height, width = 224, 224

def get_inputs():
    return [jnp.random.rand(batch_size, num_input_features, height, width)]

def get_init_inputs():
    return [num_layers, num_input_features, growth_rate]