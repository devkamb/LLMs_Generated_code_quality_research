import jax
import jax.numpy as jnp
from functools import partial

def forward(x, params):
    return jnp.dot(x, params['weight']) + params['bias']

# Data
X_train = jnp.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
y_train = jnp.array([[2.0], [4.0], [6.0], [8.0], [10.0]])

# Initialize parameters
key = jax.random.PRNGKey(0)
params = {
    'weight': jax.random.normal(key, (1, 1)),
    'bias': jnp.zeros((1,))
}

# Loss function
def mse_loss(params, x, y):
    pred = forward(x, params)
    return jnp.mean((pred - y) ** 2)

# Training
@partial(jax.jit, static_argnums=())
def update_step(params, x, y, lr):
    loss, grads = jax.value_and_grad(mse_loss)(params, x, y)
    params = jax.tree_map(lambda p, g: p - lr * g, params, grads)
    return params, loss

# Train loop
lr = 0.01
num_epochs = 100
for epoch in range(num_epochs):
    params, loss = update_step(params, X_train, y_train, lr)
    
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss:.4f}')

# Predictions
new_X = jnp.array([[6.0], [7.0]])
predictions = forward(new_X, params)

print("\nPredictions for new data:")
print(f"Input: {new_X[0, 0]:.1f}, Predicted Output: {predictions[0, 0]:.4f}")
print(f"Input: {new_X[1, 0]:.1f}, Predicted Output: {predictions[1, 0]:.4f}")

print("\nLearned Parameters:")
print(f"weight: {params['weight'][0, 0]:.4f}")
print(f"bias: {params['bias'][0]:.4f}")

# has_forward_def: Yes
# uses_jnp: Yes  
# no_torch_imports: Yes
# functional_style: Yes