import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a matrix multiplication, division, summation, and scaling.
    """
    def __init__(self, input_size, hidden_size, scaling_factor):
        self.weight = jax.random.normal(jax.random.PRNGKey(0), (hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, input_size).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, hidden_size).
        """
        x = jnp.matmul(x, self.weight.T)  # Gemm
        x = x / 2  # Divide
        x = jnp.sum(x, axis=1, keepdims=True)  # Sum
        x = x * self.scaling_factor  # Scaling
        return x


batch_size = 1024  
input_size = 8192  
hidden_size = 8192 
scaling_factor = 1.5

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(1), (batch_size, input_size))]

def get_init_inputs():
    return [input_size, hidden_size, scaling_factor]