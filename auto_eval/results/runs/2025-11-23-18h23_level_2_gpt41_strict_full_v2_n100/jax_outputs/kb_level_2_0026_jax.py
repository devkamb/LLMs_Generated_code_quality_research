import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.core import freeze, unfreeze
import numpy as np

class Model(nn.Module):
    """
    Simple model that performs a GEMM (general matrix multiplication), applies scaling, 
    and then batch normalization.
    """
    in_features: int
    out_features: int
    scale_shape: tuple
    eps: float = 1e-5
    momentum: float = 0.1

    @nn.compact
    def __call__(self, x, train=True):
        x = nn.Dense(self.out_features)(x)
        scale = self.param('scale', nn.initializers.normal(), self.scale_shape)
        x = x * scale
        x = nn.BatchNorm(use_running_average=not train, 
                         momentum=self.momentum, 
                         epsilon=self.eps,
                         use_bias=True, 
                         use_scale=True)(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
scale_shape = (out_features,)

def get_inputs():
    return [jnp.array(np.random.rand(batch_size, in_features), dtype=jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, scale_shape]