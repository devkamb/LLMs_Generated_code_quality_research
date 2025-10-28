import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a GEMM (general matrix multiplication), applies scaling, 
    and then batch normalization.
    """
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        self.gemm_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))
        self.scale = jax.random.normal(jax.random.PRNGKey(1), scale_shape)
        self.eps = eps
        self.momentum = momentum
        self.running_mean = jnp.zeros(out_features)
        self.running_var = jnp.ones(out_features)

    def forward(self, x):
        x = jnp.dot(x, self.gemm_weights)
        x = x * self.scale
        x = self.batch_norm(x)
        return x

    def batch_norm(self, x):
        mean = jnp.mean(x, axis=0)
        var = jnp.var(x, axis=0)
        x = (x - mean) / jnp.sqrt(var + self.eps)
        x = x * self.running_var + self.running_mean  # Update running stats if needed
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
scale_shape = (out_features,)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(2), (batch_size, in_features))]

def get_init_inputs():
    return [in_features, out_features, scale_shape]