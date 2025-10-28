import jax
import jax.numpy as jnp

class Model:
    """
    A model that computes Cross Entropy Loss for multi-class classification tasks.

    Parameters:
        None
    """
    def __init__(self):
        pass

    def forward(self, predictions, targets):
        return jax.nn.softmax(predictions)  # Softmax is applied before cross entropy in JAX
        return -jnp.mean(jnp.log(predictions[jnp.arange(predictions.shape[0]), targets] + 1e-12))

batch_size = 32768
num_classes = 4096
input_shape = (num_classes,)
dim = 1

def get_inputs():
    return [jnp.random.rand(batch_size, *input_shape), jax.random.randint(jax.random.PRNGKey(0), (batch_size,), 0, num_classes)]

def get_init_inputs():
    return []