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
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')
        
        # Calculate output dimensions
        if self.ceil_mode:
            output_dim1 = jnp.ceil((x.shape[2] + 2 * self.padding - self.dilation * (self.kernel_size - 1)) / self.stride).astype(int)
            output_dim2 = jnp.ceil((x.shape[3] + 2 * self.padding - self.dilation * (self.kernel_size - 1)) / self.stride).astype(int)
            output_dim3 = jnp.ceil((x.shape[4] + 2 * self.padding - self.dilation * (self.kernel_size - 1)) / self.stride).astype(int)
        else:
            output_dim1 = jnp.floor((x.shape[2] + 2 * self.padding - self.dilation * (self.kernel_size - 1)) / self.stride).astype(int)
            output_dim2 = jnp.floor((x.shape[3] + 2 * self.padding - self.dilation * (self.kernel_size - 1)) / self.stride).astype(int)
            output_dim3 = jnp.floor((x.shape[4] + 2 * self.padding - self.dilation * (self.kernel_size - 1)) / self.stride).astype(int)

        # Initialize output tensor
        output = jnp.full((x.shape[0], x.shape[1], output_dim1, output_dim2, output_dim3), -jnp.inf)

        for i in range(output_dim1):
            for j in range(output_dim2):
                for k in range(output_dim3):
                    start_i = i * self.stride
                    start_j = j * self.stride
                    start_k = k * self.stride
                    end_i = start_i + self.kernel_size * self.dilation
                    end_j = start_j + self.kernel_size * self.dilation
                    end_k = start_k + self.kernel_size * self.dilation
                    
                    region = x_padded[:, :, start_i:end_i:self.dilation, start_j:end_j:self.dilation, start_k:end_k:self.dilation]
                    output[:, :, i, j, k] = jnp.max(region, axis=(-1, -2, -3))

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