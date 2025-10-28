import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a HardSigmoid activation.
    """
    def __init__(self):
        pass

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies HardSigmoid activation to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of any shape.

        Returns:
            jnp.ndarray: Output tensor with HardSigmoid applied, same shape as input.
        """
        return jnp.clip(x, 0, 1) * (x >= 0) + jnp.clip(x + 1, 0, 1) * (x < 0)

batch_size = 4096
dim = 393216

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed