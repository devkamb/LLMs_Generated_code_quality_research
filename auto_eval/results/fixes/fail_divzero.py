import jax.numpy as jnp

def safe_division(a, b):
    return jnp.divide(a, b, where=b != 0)

x = safe_division(1, 0)