import jax
import jax.numpy as jnp

class Model:
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        self.maxpool = jax.nn.MaxPool1D(kernel_size=kernel_size, strides=stride or kernel_size, padding=padding, dilation=dilation, return_indices=return_indices)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.maxpool(x)

batch_size = 64
features = 192
sequence_length = 65536

kernel_size = 8
stride = 1
padding = 4
dilation = 3            

return_indices = False

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, sequence_length))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation, return_indices]