import jax
import jax.numpy as jnp
from flax import linen as nn
import math

class NewGELU(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    @nn.compact
    def __call__(self, x):
        return 0.5 * x * (1.0 + jnp.tanh(jnp.sqrt(2.0 / jnp.pi) * (x + 0.044715 * jnp.power(x, 3.0))))

class CausalSelfAttention(nn.Module):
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
        # Causal mask: (1, 1, max_seqlen, max_seqlen)
        bias = jnp.tril(jnp.ones((self.max_seqlen, self.max_seqlen), dtype=jnp.float32))
        self.bias = bias[None, None, :, :]

    def __call__(self, x, *, deterministic):
        B, T, C = x.shape

        # Linear projection and split into q, k, v
        qkv = self.c_attn(x)  # (B, T, 3 * n_embd)
        q, k, v = jnp.split(qkv, 3, axis=2)
        # Reshape for multi-head: (B, nh, T, hs)
        nh = self.n_head
        hs = C // nh
        k = k.reshape(B, T, nh, hs).transpose(0, 2, 1, 3)
        q = q.reshape(B, T, nh, hs).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, nh, hs).transpose(0, 2, 1, 3)

        # Attention scores
        att = jnp.einsum('bnth,bnsh->bnts', q, k) * (1.0 / math.sqrt(hs))
        # Causal mask
        mask = self.bias[:, :, :T, :T]
        att = jnp.where(mask == 0, -1e10, att)
        att = nn.softmax(att, axis=-1)
        att = self.attn_dropout(att, deterministic=deterministic)
        y = jnp.einsum('bnts,bnsh->bnth', att, v)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)

        y = self.c_proj(y)
        y = self.resid_dropout(y, deterministic=deterministic)
        return y

class Model(nn.Module):
    n_embd: int
    n_head: int
    attn_pdrop: float
    resid_pdrop: float
    max_seqlen: int

    def setup(self):
        self.ln_1 = nn.LayerNorm()
        self.attn = CausalSelfAttention(
            n_embd=self.n_embd,
            n_head=self.n_head,
            attn_pdrop=self.attn_pdrop,
            resid_pdrop=self.resid_pdrop,
            max_seqlen=self.max_seqlen,
        )
        self.ln_2 = nn.LayerNorm()
        self.c_fc = nn.Dense(4 * self.n_embd)
        self.act = NewGELU()
        self.c_proj = nn.Dense(self.n_embd)
        self.dropout = nn.Dropout(self.resid_pdrop)

    def mlpf(self, x, *, deterministic):
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        x = self.dropout(x, deterministic=deterministic)
        return x

    def __call__(self, x, *, deterministic):
        x = x + self.attn(self.ln_1(x), deterministic=deterministic)
        x = x + self.mlpf(self.ln_2(x), deterministic=deterministic)
        return x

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