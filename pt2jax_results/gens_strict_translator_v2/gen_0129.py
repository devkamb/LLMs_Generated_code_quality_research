import jax
import jax.numpy as jnp
import math

class Model:
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    def __init__(self):
        pass
    
    def forward(self, x):
        return 0.5 * x * (1.0 + jax.nn.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * jnp.power(x, 3.0))))

batch_size = 8192
dim = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, dim)]

def get_init_inputs():
    return []