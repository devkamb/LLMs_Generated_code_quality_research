import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_features: int
    num_groups: int

    def setup(self):
        self.gn = nn.GroupNorm(num_groups=self.num_groups, num_channels=self.num_features)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.gn(x)

batch_size = 112
features = 64
num_groups = 8
dim1 = 512
dim2 = 512

def get_inputs():
    x = jnp.random.rand(batch_size, features, dim1, dim2).astype(jnp.float32)
    return [x]

def get_init_inputs():
    return Model(num_features=features, num_groups=num_groups)