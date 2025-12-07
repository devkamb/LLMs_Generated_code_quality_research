import jax
import jax.numpy as jnp

def rearrange_blocks(x, block_len):
    # x: (b, seq, ...)
    b, seq = x.shape[:2]
    c = seq // block_len
    new_shape = (b, c, block_len) + x.shape[2:]
    return x.reshape(new_shape)

def reverse_rearrange_blocks(x):
    # x: (b, c, l, ...)
    b, c, l = x.shape[:3]
    new_shape = (b, c * l) + x.shape[3:]
    return x.reshape(new_shape)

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
        k1, k2, k3 = jax.random.split(key, 3)
        self.A = jax.random.normal(k1, (batch_size, seq_length, n_heads))
        self.B = jax.random.normal(k2, (batch_size, seq_length, n_heads, d_state))
        self.C = jax.random.normal(k3, (batch_size, seq_length, n_heads, d_state))

    def segsum(self, x):
        # x: (..., T)
        T = x.shape[-1]
        x_cumsum = jnp.cumsum(x, axis=-1)
        x_cumsum_exp = x_cumsum[..., :, None] - x_cumsum[..., None, :]
        mask = jnp.tril(jnp.ones((T, T), dtype=bool))
        x_segsum = jnp.where(mask, x_cumsum_exp, -jnp.inf)
        return x_segsum

    def forward(self, X, initial_states=None):
        # X: (batch, length, n_heads, d_head)
        block_len = self.block_len

        # Rearrange into blocks/chunks
        X_blocks = rearrange_blocks(X, block_len)
        A_blocks = rearrange_blocks(self.A, block_len)
        B_blocks = rearrange_blocks(self.B, block_len)
        C_blocks = rearrange_blocks(self.C, block_len)

        # A_blocks: (b, c, l, h) -> (b, h, c, l)
        A_blocks = jnp.transpose(A_blocks, (0, 3, 1, 2))
        A_cumsum = jnp.cumsum(A_blocks, axis=-1)  # (b, h, c, l)

        # 1. Compute diagonal block outputs
        # L = exp(segsum(A_blocks)) -> (b, h, l, l)
        L = jnp.exp(self.segsum(A_blocks))  # (b, h, l, l)
        # C_blocks: (b, c, l, h, d_state)
        # B_blocks: (b, c, l, h, d_state)
        # X_blocks: (b, c, l, h, d_head)
        # L: (b, h, l, l)
        # We need to align dims for einsum
        # Let's expand L to (b, 1, l, l, h, 1)
        L_exp = L[:, None, :, :, :, None]  # (b, 1, h, l, l, 1)
        # C_blocks: (b, c, l, h, d_state)
        # B_blocks: (b, c, l, h, d_state)
        # X_blocks: (b, c, l, h, d_head)
        # We'll use einsum to match PyTorch's:
        # "bclhn,bcshn,bhcls,bcshp->bclhp"
        # But in JAX, let's do:
        # C_blocks: (b, c, l, h, d_state)
        # B_blocks: (b, c, l, h, d_state)
        # L: (b, h, l, l)
        # X_blocks: (b, c, l, h, d_head)
        # We'll need to sum over s and n (l and d_state)
        # Let's expand dims to align
        # We'll use a for loop for clarity and correctness

        b, c, l, h, p = C_blocks.shape[0], C_blocks.shape[1], C_blocks.shape[2], C_blocks.shape[3], X_blocks.shape[-1]
        d_state = C_blocks.shape[-1]

        # Y_diag: (b, c, l, h, p)
        def compute_Y_diag(bi, ci):
            # C: (l, h, d_state)
            # B: (l, h, d_state)
            # X: (l, h, p)
            # L: (h, l, l)
            C = C_blocks[bi, ci]  # (l, h, d_state)
            B = B_blocks[bi, ci]  # (l, h, d_state)
            X = X_blocks[bi, ci]  # (l, h, p)
            Lh = L[bi]  # (h, l, l)
            # We'll compute for each h
            def compute_h(h_idx):
                # C: (l, d_state)
                # B: (l, d_state)
                # X: (l, p)
                # L: (l, l)
                Ch = C[:, h_idx, :]  # (l, d_state)
                Bh = B[:, h_idx, :]  # (l, d_state)
                Xh = X[:, h_idx, :]  # (l, p)
                Lhh = Lh[h_idx]      # (l, l)
                # einsum over s, n: sum_s sum_n C[l, n] * B[s, n] * L[l, s] * X[s, p]
                # -> for each l, p
                # We'll do:
                # Y[l, p] = sum_{s, n} C[l, n] * B[s, n] * L[l, s] * X[s, p]
                # Let's expand dims:
                # C[l, n] -> (l, 1, n, 1)
                # B[s, n] -> (1, s, n, 1)
                # L[l, s] -> (l, s, 1, 1)
                # X[s, p] -> (1, s, 1, p)
                C_exp = Ch[:, None, :, None]
                B_exp = Bh[None, :, :, None]
                L_exp = Lhh[:, :, None, None]
                X_exp = Xh[None, :, None, :]
                prod = C_exp * B_exp * L_exp * X_exp  # (l, s, n, p)
                Y = jnp.sum(prod, axis=(1,2))  # sum over s, n -> (l, p)
                return Y
            Yh = jax.vmap(compute_h)(jnp.arange(h))
            # Yh: (h, l, p) -> (l, h, p)
            return jnp.transpose(Yh, (1,0,2))
        Y_diag = jax.vmap(lambda bi: jax.vmap(lambda ci: compute_Y_diag(bi, ci))(jnp.arange(c)))(jnp.arange(b))
        # Y_diag: (b, c, l, h, p)

        # 2. Compute intra-chunk states
        # decay_states = exp(A_cumsum[:, :, :, -1:] - A_cumsum)
        # A_cumsum: (b, h, c, l)
        decay_states = jnp.exp(A_cumsum[:, :, :, -1:] - A_cumsum)  # (b, h, c, l)
        # B_blocks: (b, c, l, h, d_state)
        # X_blocks: (b, c, l, h, d_head)
        # We'll sum over l
        # states: (b, c, h, d_head, d_state)
        def compute_states(bi, ci):
            # B: (l, h, d_state)
            # decay: (h, l)
            # X: (l, h, d_head)
            B = B_blocks[bi, ci]  # (l, h, d_state)
            decay = decay_states[bi, :, ci]  # (h, l)
            X = X_blocks[bi, ci]  # (l, h, d_head)
            # For each h, p, n: sum over l: B[l, h, n] * decay[h, l] * X[l, h, p]
            def compute_h(h_idx):
                B_h = B[:, h_idx, :]  # (l, d_state)
                decay_h = decay[h_idx]  # (l,)
                X_h = X[:, h_idx, :]    # (l, d_head)
                # (l, d_state) * (l, 1) * (l, d_head)
                # We'll do outer product over l, then sum over l
                # For each n, p: sum_l B[l, n] * decay[l] * X[l, p]
                prod = B_h * decay_h[:, None]  # (l, d_state)
                # Now, for each p, n: sum_l prod[l, n] * X[l, p]
                # We'll do: (l, d_state)T @ (l, d_head) -> (d_state, d_head)
                # But we want (d_head, d_state)
                res = jnp.dot(X_h.T, prod)  # (d_head, d_state)
                return res
            states_h = jax.vmap(compute_h)(jnp.arange(h))  # (h, d_head, d_state)
            # (h, d_head, d_state) -> (h, d_head, d_state)
            return states_h
        states = jax.vmap(lambda bi: jax.vmap(lambda ci: compute_states(bi, ci))(jnp.arange(c)))(jnp.arange(b))
        # states: (b, c, h, d_head, d_state)

        # 3. Compute inter-chunk recurrence
        if initial_states is None:
            initial_states = jnp.zeros_like(states[:, :1])  # (b, 1, h, d_head, d_state)
        states_cat = jnp.concatenate([initial_states, states], axis=1)  # (b, c+1, h, d_head, d_state)

        # decay_chunk = exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
        # A_cumsum[:, :, :, -1]: (b, h, c)
        A_last = A_cumsum[:, :, :, -1]  # (b, h, c)
        # Pad (1, 0) on last axis
        A_last_padded = jnp.pad(A_last, ((0,0),(0,0),(1,0)), mode='constant')
        decay_chunk = jnp.exp(self.segsum(A_last_padded))  # (b, h, c+1, c+1)

        # new_states = einsum("bhzc,bchpn->bzhpn", decay_chunk, states_cat)
        # decay_chunk: (b, h, z, c+1)
        # states_cat: (b, c+1, h, d_head, d_state)
        # We'll do: for z in c+1, sum over c+1: decay_chunk[b, h, z, s] * states_cat[b, s, h, d_head, d_state]
        def compute_new_states(bi):
            # decay_chunk: (h, c+1, c+1)
            # states_cat: (c+1, h, d_head, d_state)
            dc = decay_chunk[bi]  # (h, c+1, c+1)
            sc = states_cat[bi]   # (c+1, h, d_head, d_state)
            def compute_z(z_idx):
                # For each h, sum over s
                def compute_h(h_idx):
                    # dc: (c+1,)
                    # sc: (c+1, d_head, d_state)
                    weights = dc[h_idx, z_idx]  # (c+1,)
                    # weighted sum over s
                    weighted = weights[:, None, None] * sc[:, h_idx]
                    return jnp.sum(weighted, axis=0)  # (d_head, d_state)
                return jax.vmap(compute_h)(jnp.arange(h))  # (h, d_head, d_state)
            return jax.vmap(compute_z)(jnp.arange(c+1))  # (c+1, h, d_head, d_state)
        new_states = jax.vmap(compute_new_states)(jnp.arange(b))  # (b, c+1, h, d_head, d_state)
        # states = new_states[:, :-1]
        states = new_states[:, :-1]  # (b, c, h, d_head, d_state)

        # 4. Compute state-to-output conversion
        # state_decay_out = exp(A_cumsum)
        state_decay_out = jnp.exp(A_cumsum)  # (b, h, c, l)
        # C_blocks: (b, c, l, h, d_state)
        # states: (b, c, h, d_head, d_state)
        # state_decay_out: (b, h, c, l)
        # We'll do: einsum('bclhn,bchpn,bhcl->bclhp', C_blocks, states, state_decay_out)
        # C_blocks: (b, c, l, h, d_state)
        # states: (b, c, h, d_head, d_state)
        # state_decay_out: (b, h, c, l)
        def compute_Y_off(bi, ci):
            # C: (l, h, d_state)
            # states: (h, d_head, d_state)
            # decay: (h, l)
            C = C_blocks[bi, ci]  # (l, h, d_state)
            S = states[bi, ci]    # (h, d_head, d_state)
            decay = state_decay_out[bi, :, ci]  # (h, l)
            # For each l, h, p: sum_n C[l, h, n] * S[h, p, n] * decay[h, l]
            # We'll do: for l in block, h in n_heads, p in d_head
            def compute_l(l_idx):
                def compute_h(h_idx):
                    C_lh = C[l_idx, h_idx]  # (d_state,)
                    S_hp = S[h_idx]         # (d_head, d_state)
                    d = decay[h_idx, l_idx]
                    # sum_n C_lh[n] * S_hp[p, n] * d
                    # For each p: sum_n C_lh[n] * S_hp[p, n]
                    prod = jnp.dot(S_hp, C_lh) * d  # (d_head,)
                    return prod
                return jax.vmap(compute_h)(jnp.arange(h))  # (h, d_head)
            Y = jax.vmap(compute_l)(jnp.arange(l))  # (l, h, d_head)
            # (l, h, d_head) -> (l, h, d_head)
            return Y
        Y_off = jax.vmap(lambda bi: jax.vmap(lambda ci: compute_Y_off(bi, ci))(jnp.arange(c)))(jnp.arange(b))
        # Y_off: (b, c, l, h, d_head)
        # Transpose to (b, c, l, h, d_head)
        # Combine diagonal and off-diagonal terms
        Y = Y_diag + Y_off
        Y = reverse_rearrange_blocks(Y)  # (b, seq_length, h, d_head)
        return Y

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