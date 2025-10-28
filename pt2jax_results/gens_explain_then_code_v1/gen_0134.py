import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_features: int
    out_features: int
    kernel_size: int
    scale_factor: float

    def setup(self):
        self.matmul = nn.Dense(self.out_features)

    def __call__(self, x):
        x = self.matmul(x)
        x = nn.max_pool(x[:, None, :], window_shape=(1, self.kernel_size), strides=(1, self.kernel_size), padding='VALID').squeeze(1)
        x = jnp.sum(x, axis=1)
        x = x * self.scale_factor
        return x

batch_size = 128
in_features = 32768
out_features = 32768
kernel_size = 2
scale_factor = 0.5

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, kernel_size, scale_factor]