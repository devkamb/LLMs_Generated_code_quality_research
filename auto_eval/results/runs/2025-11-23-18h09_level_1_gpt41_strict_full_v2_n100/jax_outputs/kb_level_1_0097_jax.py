import jax
import jax.numpy as jnp

class Model:
    """
    A model that computes Kullback-Leibler Divergence for comparing two distributions.

    Parameters:
        None
    """
    def __init__(self):
        pass

    def __call__(self, predictions, targets):
        # jax.scipy.special.kl_div is elementwise, so we implement KLDiv as in PyTorch:
        # torch.nn.functional.kl_div(torch.log(predictions), targets, reduction='batchmean')
        # KL(P || Q) = sum_i targets_i * (log(targets_i) - log(predictions_i))
        # PyTorch's kl_div(input, target) expects input = log Q, target = P
        # So: kl_div(log(predictions), targets) = sum targets * (log(targets) - log(predictions))
        # reduction='batchmean' divides by batch_size
        # predictions: (batch_size, input_shape)
        # targets: (batch_size, input_shape)
        # We'll sum over all elements and divide by batch_size

        # Add small epsilon for numerical stability
        eps = 1e-8
        predictions = jnp.clip(predictions, eps, 1.0)
        targets = jnp.clip(targets, eps, 1.0)
        log_predictions = jnp.log(predictions)
        log_targets = jnp.log(targets)
        kl = targets * (log_targets - log_predictions)
        kl_sum = jnp.sum(kl)
        batch_size = predictions.shape[0]
        return kl_sum / batch_size

batch_size = 8192 * 2
input_shape = (8192 * 2,)
dim = 1

def get_inputs():
    key1, key2, key3 = jax.random.split(jax.random.PRNGKey(0), 3)
    scale = jax.random.uniform(key1, ())
    preds = jax.random.uniform(key2, (batch_size, *input_shape)) * scale
    preds = jax.nn.softmax(preds, axis=-1)
    targets = jax.random.uniform(key3, (batch_size, *input_shape))
    targets = jax.nn.softmax(targets, axis=-1)
    return [preds, targets]

def get_init_inputs():
    return []