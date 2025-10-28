import jax
import jax.numpy as jnp

def mish(x):
    return x * jax.nn.tanh(jax.nn.softplus(x))

def model(x, in_features, out_features):
    linear_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))
    x = jnp.dot(x, linear_weights)
    x = mish(x)
    x = mish(x)
    return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]