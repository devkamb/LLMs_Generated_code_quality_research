import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_features: int
    out_features: int
    num_groups: int
    bias_shape: tuple

    def setup(self):
        self.matmul = nn.Dense(self.out_features)
        self.bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        self.group_norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=self.out_features)

    def __call__(self, x):
        x = self.matmul(x)
        x = jax.nn.sigmoid(x) * x  # Swish activation
        x = x + self.bias
        x = self.group_norm(x)
        return x

batch_size = 32768
in_features = 1024
out_features = 4096
num_groups = 64
bias_shape = (out_features,)

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, num_groups, bias_shape]