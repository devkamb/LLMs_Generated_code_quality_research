import jax
import jax.numpy as jnp

def hinge_loss(predictions, targets):
    return jnp.mean(jnp.maximum(1 - predictions * targets, 0))

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, *input_shape)), 
            jax.random.randint(jax.random.PRNGKey(1), (batch_size,), 0, 2).astype(jnp.float32) * 2 - 1]

def get_init_inputs():
    return []