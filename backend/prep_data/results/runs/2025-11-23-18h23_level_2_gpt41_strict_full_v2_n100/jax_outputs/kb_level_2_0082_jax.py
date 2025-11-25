import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication (Gemm), Batch Normalization, scaling, and Softmax.
    """
    in_features: int
    out_features: int
    bn_eps: float = 1e-5
    bn_momentum: float = 0.1
    scale_shape: tuple = (1,)

    @nn.compact
    def __call__(self, x, train: bool = True):
        x = nn.Dense(self.out_features)(x)
        x = nn.BatchNorm(use_running_average=not train, 
                         momentum=1.0 - self.bn_momentum, 
                         epsilon=self.bn_eps)(x)
        scale = self.param('scale', nn.initializers.ones, self.scale_shape)
        x = scale * x
        x = nn.softmax(x, axis=1)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
bn_eps = 1e-5
bn_momentum = 0.1
scale_shape = (1,)

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, bn_eps, bn_momentum, scale_shape]