import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_features, out_features, scaling_factor):
        self.matmul = jax.nn.Dense(out_features)
        self.scaling_factor = scaling_factor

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