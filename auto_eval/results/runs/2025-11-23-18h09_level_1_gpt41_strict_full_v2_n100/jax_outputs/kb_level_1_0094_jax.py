import jax
import jax.numpy as jnp

class Model:
    """
    A model that computes Cross Entropy Loss for multi-class classification tasks.

    Parameters:
        None
    """
    def __init__(self):
        pass

    def __call__(self, predictions, targets):
        # predictions: [batch_size, num_classes], logits
        # targets: [batch_size], integer class labels
        log_probs = jax.nn.log_softmax(predictions, axis=1)
        nll = -jnp.take_along_axis(log_probs, targets[:, None], axis=1).squeeze(axis=1)
        return nll.mean()

batch_size = 32768
num_classes = 4096
input_shape = (num_classes,)
dim = 1

def get_inputs():
    rng = jax.random.PRNGKey(0)
    rng_pred, rng_target = jax.random.split(rng)
    predictions = jax.random.uniform(rng_pred, (batch_size, *input_shape))
    targets = jax.random.randint(rng_target, (batch_size,), 0, num_classes)
    return [predictions, targets]

def get_init_inputs():
    return []