import jax
import jax.numpy as jnp

class Model:
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding)), mode='constant')
        output_length = (x.shape[2] + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        
        def max_pooling_1d(x):
            return jax.lax.reduce_window(
                x,
                -jnp.inf,
                jax.lax.max,
                window_dimensions=(1, self.kernel_size),
                strides=(1, self.stride),
                padding='VALID'
            )

        return max_pooling_1d(x_padded)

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