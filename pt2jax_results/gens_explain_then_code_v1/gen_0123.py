import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_features: int
    out_features: int
    scaling_factor: float

    def setup(self):
        self.matmul = nn.Dense(self.out_features)

    def __call__(self, x):
        x = self.matmul(x)
        original_x = x
        x = x * self.scaling_factor
        x = x + original_x
        return x

batch_size = 16384
in_features = 4096
out_features = 4096
scaling_factor = 0.5

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor]