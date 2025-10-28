import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a GEMM, scaling, hardtanh, and GELU activation.
    """
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        self.gemm = jax.nn.Dense(out_features)  # Using JAX's Dense layer
        self.scaling_factor = scaling_factor
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        x = self.gemm(x)
        x = x * self.scaling_factor
        x = jnp.clip(x, self.hardtanh_min, self.hardtanh_max)  # Hardtanh
        x = jax.nn.gelu(x)  # GELU activation
        return x

batch_size = 2048
in_features = 8192
out_features = 8192
scaling_factor = 0.5
hardtanh_min = -2
hardtanh_max = 2

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max]