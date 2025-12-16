import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a GEMM, scaling, hardtanh, and GELU activation.
    """
    in_features: int
    out_features: int
    scaling_factor: float
    hardtanh_min: float
    hardtanh_max: float

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.out_features)(x)
        x = x * self.scaling_factor
        x = jnp.clip(x, self.hardtanh_min, self.hardtanh_max)
        x = nn.gelu(x)
        return x

batch_size = 2048
in_features = 8192
out_features = 8192
scaling_factor = 0.5
hardtanh_min = -2
hardtanh_max = 2

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max]