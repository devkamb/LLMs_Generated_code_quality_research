import jax.numpy as jnp

def safe_division(numerator, denominator):
    return jnp.divide(numerator, denominator, where=denominator != 0)

x = safe_division(1, 0)