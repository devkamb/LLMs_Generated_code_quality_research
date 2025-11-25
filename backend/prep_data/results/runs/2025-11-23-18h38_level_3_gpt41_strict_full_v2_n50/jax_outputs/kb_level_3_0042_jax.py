import jax
import jax.numpy as jnp

class Model:
    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64, key=None):
        assert seq_length % block_len == 0, "Sequence length must be divisible by block length"
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len

        if key is None:
            key = jax.random.PRNGKey(0)
        kA, kB, kC = jax.random.split(key, 3)
        self.A = jax.random.normal(kA, (batch_size, seq_length, n_heads))
        self.B = jax.random.normal(kB, (batch_size, seq_length, n_heads, d_state))
        self.C = jax.random.normal(kC, (batch_size, seq_length, n_heads, d_state))

    def rearrange_blocks(self, x, l):
        # x: (b, seq, ...)
        b = x.shape[0]
        seq = x.shape[1]
        c = seq // l
        new_shape = (b, c, l) + x.shape[2:]
        return x.reshape(new_shape)

    def segsum(self, x):
        # x: (..., T)
        T = x.shape[-1]
        x_cumsum = jnp.cumsum(x, axis=-1)
        x_cumsum_exp = jnp.expand_dims(x_cumsum, axis=-2)  # (..., 1, T)
        x_cumsum_exp2 = jnp.expand_dims(x_cumsum, axis=-1) # (..., T, 1)
        x_segsum = x_cumsum_exp - x_cumsum_exp2  # (..., T, T)
        mask = jnp.tril(jnp.ones((T, T), dtype=bool), k=0)
        # Broadcast mask to x_segsum shape
        mask = jnp.broadcast_to(mask, x_segsum.shape)
        x_segsum = jnp.where(mask, x_segsum, -jnp.inf)
        return x_segsum

    def forward(self, X, initial_states=None):
        # X: (batch, length, n_heads, d_head)
        # Rearrange into blocks/chunks
        X_blocks = self.rearrange_blocks(X, self.block_len)
        A_blocks = self.rearrange_blocks(self.A, self.block_len)
        B_blocks = self.rearrange_blocks(self.B, self.block_len)
        C_blocks = self.rearrange_blocks(self.C, self.block_len)

        # A_blocks: (b, c, l, h) -> (b, h, c, l)
        A_blocks = jnp.transpose(A_blocks, (0, 3, 1, 2))
        A_cumsum = jnp.cumsum(A_blocks, axis=-1)  # (b, h, c, l)

        # 1. Compute diagonal block outputs
        L = jnp.exp(self.segsum(A_blocks))  # (b, h, c, l, l)
        # C_blocks: (b, c, l, h, d_state)
        # B_blocks: (b, c, l, h, d_state)
        # X_blocks: (b, c, l, n_heads, d_head)
        # We'll need to align axes for einsum
        # Let's expand dims to match
        # C_blocks: (b, c, l, h, d_state)
        # B_blocks: (b, c, l, h, d_state)
        # L: (b, h, c, l, l)
        # X_blocks: (b, c, l, h, d_head)
        # We'll use: "b c l h n, b c l h p, b h c l s, b c s h p -> b c l h p"
        # But PyTorch code uses: "bclhn,bcshn,bhcls,bcshp->bclhp"
        # Let's transpose X_blocks to (b, c, l, h, d_head)
        # We'll need to align axes for einsum
        # Let's use the same notation as PyTorch
        # C_blocks: (b, c, l, h, d_state) -> b c l h n
        # B_blocks: (b, c, s, h, d_state) -> b c s h n
        # L: (b, h, c, l, s) -> b h c l s
        # X_blocks: (b, c, s, h, p) -> b c s h p
        # Output: b c l h p
        Y_diag = jnp.einsum(
            "bclhn,bcshn,bhcls,bcshp->bclhp",
            C_blocks, B_blocks, L, X_blocks
        )

        # 2. Compute intra-chunk states
        # decay_states = exp(A_cumsum[:, :, :, -1:] - A_cumsum)
        # A_cumsum: (b, h, c, l)
        last_A = A_cumsum[..., -1:]  # (b, h, c, 1)
        decay_states = jnp.exp(last_A - A_cumsum)  # (b, h, c, l)
        # B_blocks: (b, c, l, h, d_state) -> (b, c, l, h, d_state)
        # decay_states: (b, h, c, l) -> (b, c, l, h)
        decay_states_t = jnp.transpose(decay_states, (0, 2, 3, 1))  # (b, c, l, h)
        # X_blocks: (b, c, l, h, d_head)
        # We'll need to sum over l
        # "bclhn,bclh,bclhp->bchpn"
        states = jnp.einsum(
            "bclhn,bclh,bclhp->bchpn",
            B_blocks, decay_states_t, X_blocks
        )

        # 3. Compute inter-chunk recurrence
        if initial_states is None:
            initial_states = jnp.zeros_like(states[:, :1])
        states = jnp.concatenate([initial_states, states], axis=1)  # (b, c+1, h, p, n)

        # decay_chunk = exp(self.segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
        # A_cumsum: (b, h, c, l)
        # A_cumsum[:, :, :, -1]: (b, h, c)
        last_A_cumsum = A_cumsum[..., -1]  # (b, h, c)
        # Pad (1, 0) on last axis
        last_A_cumsum_padded = jnp.pad(last_A_cumsum, ((0,0),(0,0),(1,0)), mode='constant')
        # self.segsum: (..., T)
        decay_chunk = jnp.exp(self.segsum(last_A_cumsum_padded))  # (b, h, c+1, c+1)
        # states: (b, c+1, h, p, n)
        # decay_chunk: (b, h, c+1, c+1)
        # "bhzc,bchpn->bzhpn"
        new_states = jnp.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
        return new_states[:, -1]  # (b, h, p, n)

# Test parameters
batch_size = 2048
seq_length = 128
n_heads = 8
d_head = 64
d_state = 16
block_len = 64

def get_inputs():
    key = jax.random.PRNGKey(42)
    X = jax.random.uniform(key, (batch_size, seq_length, n_heads, d_head))
    return [X]

def get_init_inputs():
    return [batch_size, seq_length, n_heads, d_head, d_state, block_len]