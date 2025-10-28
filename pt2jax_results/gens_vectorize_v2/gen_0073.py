import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a matrix multiplication, scales the result, and applies batch normalization.
    """
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        self.gemm = jax.nn.Dense(out_features)
        self.scale = jax.random.normal(jax.random.PRNGKey(0), scale_shape)
        self.bn_params = {'eps': eps, 'momentum': momentum}

    def forward(self, x):
        x = self.gemm(x)
        x = x * self.scale
        x = jax.nn.BatchNorm(use_running_average=False, **self.bn_params)(x)
        return x

batch_size = 16384
in_features = 4096
out_features = 4096
scale_shape = (out_features,)

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_features))]

def get_init_inputs():
    return [in_features, out_features, scale_shape]