import jax
import jax.numpy as jnp

class Model:
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        self.matmul = jax.nn.Dense(hidden_size)  # Using jax.nn.Dense for matrix multiplication
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def __call__(self, x):
        x = self.matmul(x)
        x = x * self.scale_factor
        x = x + x
        x = jnp.clip(x, self.clamp_min, self.clamp_max)
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)
        x = x * self.mish(x)  # Mish activation
        return x

    @staticmethod
    def mish(x):
        return x * jax.nn.tanh(jax.nn.softplus(x))

batch_size = 1024
input_size = 8192
hidden_size = 8192
scale_factor = 2.0
clamp_min = -10.0
clamp_max = 10.0

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, scale_factor, clamp_min, clamp_max]