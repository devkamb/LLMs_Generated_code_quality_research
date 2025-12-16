import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication, batch normalization, bias addition, division, and Swish activation.
    """
    in_features: int
    out_features: int
    bn_eps: float = 1e-5
    bn_momentum: float = 0.1
    bias_shape: tuple = (1,)
    divide_value: float = 1.0

    def setup(self):
        self.matmul = nn.Dense(self.out_features, use_bias=False)
        self.bn = nn.BatchNorm(use_running_average=False, momentum=1.0 - self.bn_momentum, epsilon=self.bn_eps)
        self.bias = self.param('bias', nn.initializers.normal(), self.bias_shape)

    def __call__(self, x, *, train=True):
        x = self.matmul(x)
        x = self.bn(x, use_running_average=not train)
        x = x + self.bias
        x = x / self.divide_value
        x = x * jax.nn.sigmoid(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
bn_eps = 1e-5
bn_momentum = 0.1
bias_shape = (1,)
divide_value = 1.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, bn_eps, bn_momentum, bias_shape, divide_value]