import jax
import jax.numpy as jnp
from flax import linen as nn

class MultiheadSelfAttention(nn.Module):
    embed_dim: int
    num_heads: int

    @nn.compact
    def __call__(self, x):
        # x: (seq_len, batch_size, embed_dim)
        seq_len, batch_size, embed_dim = x.shape
        head_dim = self.embed_dim // self.num_heads
        assert self.embed_dim % self.num_heads == 0, "embed_dim must be divisible by num_heads"

        # Project inputs to Q, K, V
        qkv = nn.Dense(3 * self.embed_dim, use_bias=True)(x)  # (seq_len, batch_size, 3*embed_dim)
        qkv = qkv.reshape(seq_len, batch_size, 3, self.num_heads, head_dim)
        qkv = qkv.transpose(2, 3, 1, 0, 4)  # (3, num_heads, batch_size, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each: (num_heads, batch_size, seq_len, head_dim)

        # Compute attention scores
        attn_scores = jnp.einsum('hbqd,hbkd->hbqk', q, k)  # (num_heads, batch_size, seq_len, seq_len)
        attn_scores = attn_scores / jnp.sqrt(head_dim)
        attn_weights = nn.softmax(attn_scores, axis=-1)  # (num_heads, batch_size, seq_len, seq_len)

        # Weighted sum of values
        attn_output = jnp.einsum('hbqk,hbkd->hbqd', attn_weights, v)  # (num_heads, batch_size, seq_len, head_dim)
        attn_output = attn_output.transpose(2, 1, 0, 3)  # (seq_len, batch_size, num_heads, head_dim)
        attn_output = attn_output.reshape(seq_len, batch_size, self.embed_dim)  # (seq_len, batch_size, embed_dim)

        # Final output projection
        out = nn.Dense(self.embed_dim, use_bias=True)(attn_output)  # (seq_len, batch_size, embed_dim)
        return out

class Model(nn.Module):
    embed_dim: int
    num_heads: int

    def setup(self):
        self.attn = MultiheadSelfAttention(self.embed_dim, self.num_heads)
        self.norm = nn.LayerNorm()

    def __call__(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x_reshaped = x.reshape(B, C, H * W).transpose(2, 0, 1)  # (seq_len, batch_size, embed_dim)
        attn_output = self.attn(x_reshaped)
        x_out = self.norm(attn_output + x_reshaped)
        x_out = x_out.transpose(1, 2, 0).reshape(B, C, H, W)
        return x_out

embed_dim = 128
num_heads = 4
batch_size = 2
num_channels = embed_dim
image_height = 128
image_width = 128

def get_inputs():
    return [jnp.random.rand(batch_size, num_channels, image_height, image_width).astype(jnp.float32)]

def get_init_inputs():
    return [embed_dim, num_heads]