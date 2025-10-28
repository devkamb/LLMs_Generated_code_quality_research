import jax
import jax.numpy as jnp

class Model:
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.ceil_mode = ceil_mode

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.max_pool_3d(x)

    def max_pool_3d(self, x: jnp.ndarray) -> jnp.ndarray:
        # Apply padding
        x = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding)))

        # Calculate output dimensions
        output_dim1 = (x.shape[2] - self.kernel_size) // self.stride + 1
        output_dim2 = (x.shape[3] - self.kernel_size) // self.stride + 1
        output_dim3 = (x.shape[4] - self.kernel_size) // self.stride + 1

        if self.ceil_mode:
            output_dim1 = jnp.ceil((x.shape[2] - self.kernel_size) / self.stride).astype(int) + 1
            output_dim2 = jnp.ceil((x.shape[3] - self.kernel_size) / self.stride).astype(int) + 1
            output_dim3 = jnp.ceil((x.shape[4] - self.kernel_size) / self.stride).astype(int) + 1

        # Create output tensor
        output = jnp.full((x.shape[0], x.shape[1], output_dim1, output_dim2, output_dim3), -jnp.inf)

        for i in range(output_dim1):
            for j in range(output_dim2):
                for k in range(output_dim3):
                    x_slice = x[:, :, 
                                 i * self.stride:i * self.stride + self.kernel_size,
                                 j * self.stride:j * self.stride + self.kernel_size,
                                 k * self.stride:k * self.stride + self.kernel_size]
                    output[:, :, i, j, k] = jnp.max(x_slice, axis=(2, 3, 4))

        return output

batch_size = 16
channels = 32
dim1 = 128
dim2 = 128
dim3 = 128
kernel_size = 3
stride = 2
padding = 1
dilation = 3

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, dim1, dim2, dim3))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation]