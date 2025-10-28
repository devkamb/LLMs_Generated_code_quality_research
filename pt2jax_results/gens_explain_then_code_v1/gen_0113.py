import jax
import jax.numpy as jnp
from flax import linen as nn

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

    def setup(self):
        self.gemm = nn.Dense(self.out_features)
        self.scale = self.param('scale', nn.initializers.normal(), self.scale_shape)
        self.bn = nn.BatchNorm(use_running_average=False, epsilon=self.eps, momentum=self.momentum)

    def __call__(self, x):
        x = self.gemm(x)
        x = x * self.scale
        x = self.bn(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
scale_shape = (out_features,)

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scale_shape]