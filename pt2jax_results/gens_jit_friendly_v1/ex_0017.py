import jax
import jax.numpy as jnp

def avg_pool_2d(x: jnp.ndarray, kernel_size: int, stride: int = None, padding: int = 0) -> jnp.ndarray:
    if stride is None:
        stride = kernel_size
    x = jnp.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode='constant')
    batch_size, channels, height, width = x.shape
    out_height = (height - kernel_size) // stride + 1
    out_width = (width - kernel_size) // stride + 1
    pooled = jnp.zeros((batch_size, channels, out_height, out_width))

    for i in range(out_height):
        for j in range(out_width):
            h_start = i * stride
            h_end = h_start + kernel_size
            w_start = j * stride
            w_end = w_start + kernel_size
            pooled = pooled.at[:, :, i, j].set(jnp.mean(x[:, :, h_start:h_end, w_start:w_end], axis=(-2, -1)))

    return pooled

batch_size = 16
channels = 64
height = 2048
width = 2048
kernel_size = 11

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, height, width))
    return [x]

def get_init_inputs():
    return [kernel_size]