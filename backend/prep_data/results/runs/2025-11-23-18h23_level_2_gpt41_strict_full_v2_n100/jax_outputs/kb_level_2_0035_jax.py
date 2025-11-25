import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a GEMM, BatchNorm, GELU, and ReLU in sequence.
    """
    in_features: int
    out_features: int

    @nn.compact
    def __call__(self, x, *, train=True):
        x = nn.Dense(self.out_features)(x)
        x = nn.BatchNorm(use_running_average=not train, axis=-1, momentum=0.1, epsilon=1e-5)(x)
        x = nn.gelu(x)
        x = jnp.maximum(x, 0)
        return x

batch_size = 16384
in_features = 4096
out_features = 4096

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features]