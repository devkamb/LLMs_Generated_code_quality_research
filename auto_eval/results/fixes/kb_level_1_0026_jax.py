import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_features: int

    def setup(self):
        self.bn = nn.BatchNorm(use_running_average=False)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.bn(x, use_running_average=False)

batch_size = 64
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jnp.random.rand(batch_size, features, dim1, dim2).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return [features]