import math
import jax
import jax.numpy as jnp
from flax import linen as nn

class NewGELU(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    @nn.compact
    def __call__(self, x):
        return 0.5 * x * (1.0 + jnp.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * jnp.power(x, 3.0))))

class Model(nn.Module):
    n_embd: int
    n_head: int
    max_seqlen: int

    def setup(self):
        assert self.n_embd % self.n_head == 0
        self.c_attn = nn.Dense(3 * self.n_embd)
        self.c_proj = nn.Dense(self.n_embd)
        # Causal mask: shape (1, 1, max_seqlen, max_seqlen)
        bias = jnp.tril(jnp.ones((self.max_seqlen, self.max_seqlen), dtype=jnp.float32))
        self.bias = bias[None, None, :, :]

    def __call__(self, x):
        # x: (B, T, C)
        B, T, C = x.shape

        # Linear projection and split into q, k, v
        qkv = self.c_attn(x)  # (B, T, 3 * n_embd)
        q, k, v = jnp.split(qkv, 3, axis=2)  # Each (B, T, n_embd)

        # Reshape for multi-head: (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
        head_dim = C // self.n_head
        k = k.reshape(B, T, self.n_head, head_dim).transpose(0, 2, 1, 3)
        q = q.reshape(B, T, self.n_head, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, head_dim).transpose(0, 2, 1, 3)

        # Attention scores: (B, n_head, T, head_dim) x (B, n_head, head_dim, T) -> (B, n_head, T, T)
        att = jnp.einsum('bnth,bnhd->bntd', q, k.transpose(0,1,3,2))
        att = att / math.sqrt(head_dim)

        # Causal mask
        mask = self.bias[:, :, :T, :T]
        att = jnp.where(mask == 0, -jnp.inf, att)

        # ReLU instead of softmax
        att = jnp.maximum(att, 0.0)

        # Weighted sum: (B, n_head, T, T) x (B, n_head, T, head_dim) -> (B, n_head, T, head_dim)
        y = jnp.einsum('bnij,bnjh->bnih', att, v)

        # Re-assemble all head outputs side by side: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)

        return y

batch_size = 16
max_seqlen = 1024
n_embd = 768
n_head = 12

def get_inputs():
    return [jnp.random.rand(batch_size, max_seqlen, n_embd).astype(jnp.float32)]

def get_init_inputs():
    return [n_embd, n_head, max_seqlen]