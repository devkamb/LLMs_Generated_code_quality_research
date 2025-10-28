import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a matrix multiplication, applies sigmoid, and sums the result.
    """
    def __init__(self, input_size, hidden_size):
        self.linear_weights = jax.random.normal(jax.random.PRNGKey(0), (input_size, hidden_size))

    def __call__(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, input_size).

        Returns:
            Output tensor of shape (batch_size, 1).
        """
        x = jnp.dot(x, self.linear_weights)
        x = jax.nn.sigmoid(x)
        x = jnp.sum(x, axis=1, keepdims=True)
        return x

batch_size = 128
input_size = 32768
hidden_size = 32768

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size]