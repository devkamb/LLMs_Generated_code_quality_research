import math
import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    n_embd: int
    n_head: int
    attn_pdrop: float
    resid_pdrop: float
    max_seqlen: int

    def setup(self):
        assert self.n_embd % self.n_head == 0
        self.c_attn = nn.Dense(3 * self.n_embd)
        self.c_proj = nn.Dense(self.n_embd)
        self.attn_dropout = nn.Dropout(self.attn_pdrop)
        self.resid_dropout = nn.Dropout(self.resid_pdrop)
        # Causal mask: shape (1, 1, max_seqlen, max_seqlen)
        bias = jnp.tril(jnp.ones((self.max_seqlen, self.max_seqlen), dtype=jnp.float32))
        self.bias = bias[None, None, :, :]

    @nn.compact
    def __call__(self, x, *, deterministic: bool = True):
        B, T, C = x.shape
        n_head = self.n_head
        n_embd = self.n_embd
        head_dim = C // n_head

        # Linear projection for q, k, v
        qkv = self.c_attn(x)
        q, k, v = jnp.split(qkv, 3, axis=2)
        # Reshape and transpose to (B, n_head, T, head_dim)
        def split_heads(t):
            t = t.reshape(B, T, n_head, head_dim)
            return jnp.transpose(t, (0, 2, 1, 3))
        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # Attention scores
        att = jnp.einsum('bnth,bnsh->bnts', q, k) * (1.0 / math.sqrt(head_dim))
        # Causal mask
        mask = self.bias[:, :, :T, :T]
        att = jnp.where(mask == 0, -1e10, att)
        att = nn.softmax(att, axis=-1)
        att = self.attn_dropout(att, deterministic=deterministic)
        y = jnp.einsum('bnts,bnsh->bnth', att, v)
        # Re-assemble heads: (B, T, C)
        y = jnp.transpose(y, (0, 2, 1, 3)).reshape(B, T, C)
        y = self.c_proj(y)
        y = self.resid_dropout(y, deterministic=deterministic)
        return y

batch_size = 128
max_seqlen = 1024
seq_len = 512
n_embd = 768
n_head = 8
attn_pdrop = 0.0
resid_pdrop = 0.0

def get_inputs():
    return [jnp.random.rand(batch_size, seq_len, n_embd).astype(jnp.float32)]

def get_init_inputs():
    return [n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen]