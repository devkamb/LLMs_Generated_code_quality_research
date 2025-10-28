import jax
import jax.numpy as jnp

class Model:
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        self.fc_weights = jax.random.normal(jax.random.PRNGKey(0), (input_size, hidden_size))
        self.fc_bias = jnp.zeros(hidden_size)
        self.num_groups = num_groups
        self.eps = eps
        self.negative_slope = negative_slope

    def group_norm(self, x):
        N, C = x.shape
        G = self.num_groups
        x = x.reshape(N, G, C // G)
        mean = jnp.mean(x, axis=(1, 2), keepdims=True)
        var = jnp.var(x, axis=(1, 2), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + self.eps)
        return x.reshape(N, C)

    def leaky_relu(self, x):
        return jnp.where(x > 0, x, self.negative_slope * x)

    def __call__(self, x):
        x = jnp.dot(x, self.fc_weights) + self.fc_bias
        x = self.group_norm(x)
        x = self.leaky_relu(x)
        x = x + x
        return x

batch_size = 1024
input_size = 8192
hidden_size = 8192
num_groups = 512

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(1), (batch_size, input_size))]

def get_init_inputs():
    return [input_size, hidden_size, num_groups]