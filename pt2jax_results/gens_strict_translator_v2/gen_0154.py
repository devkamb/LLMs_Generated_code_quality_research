import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Max Pooling 1D.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Max Pooling 1D to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features, sequence_length).

        Returns:
            jnp.ndarray: Output tensor with Max Pooling 1D applied, shape (batch_size, num_features, output_sequence_length).
        """
        return jax.nn.max_pool1d(x, self.kernel_size, self.stride, self.padding, self.dilation, self.return_indices)

batch_size = 64
features = 192
sequence_length = 65536

kernel_size = 8
stride      = 1
padding     = 4
dilation    = 3            

return_indices = False

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, sequence_length))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation, return_indices]