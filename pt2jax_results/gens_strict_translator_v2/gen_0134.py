import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs matrix multiplication, max pooling, sum, and scaling.
    """
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        self.matmul = jax.nn.Dense(out_features)
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor

    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).

        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_features).
        """
        x = self.matmul(x)
        x = jax.nn.max_pool(x[:, None, :], window_shape=(1, self.kernel_size), strides=(1, self.kernel_size), padding='VALID').squeeze(1)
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