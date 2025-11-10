import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    num_features: int

    def setup(self):
        self.inorm = nn.GroupNorm(num_groups=1, num_channels=self.num_features)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.inorm(x)

batch_size = 112
features = 64
dim1 = 512
dim2 = 512

def get_inputs() -> list:
    x = jnp.random.rand(batch_size, features, dim1, dim2).astype(jnp.float32)
    return [x]

def get_init_inputs() -> list:
    return [features]