import jax
import jax.numpy as jnp

def forward(x, params):
    # x: [N, D], params['W']: [D, H], params['b']: [H]
    W, b = params['W'], params['b']
    h = jax.nn.relu(x @ W + b)
    return h

# has_forward_def: ✓
# uses_jnp: ✓ 
# no_torch_imports: ✓
# functional_style: ✓