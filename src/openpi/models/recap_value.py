"""One global scalar head. V2 regresses MC returns; quality loss is legacy v1 only."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax


class ScalarValueHead(nnx.Module):
    """No body-part outputs, ownership/feedback inputs, or action supervision."""

    def __init__(self, input_dim, *, hidden_dim=256, rngs):
        self.hidden = nnx.Linear(input_dim, hidden_dim, rngs=rngs)
        self.out = nnx.Linear(hidden_dim, 1, rngs=rngs)

    def __call__(self, features):
        return self.out(jax.nn.gelu(self.hidden(features.astype(jnp.float32))))[..., 0]


def encode_observation(backbone, observation):
    """Frozen pi0/0.5 VLM prefix + normalized measured state, without actions.

    Caller supplies the existing image/prompt/state transforms and loaded VLA.
    No label, intervention ID, timestamp, ownership or future frames are inputs.
    """
    tokens, valid, autoregressive = backbone.embed_prefix(observation)
    groups = jnp.cumsum(jnp.broadcast_to(autoregressive, valid.shape), axis=-1)
    mask = (groups[:, None, :] <= groups[:, :, None]) & valid[:, None, :] & valid[:, :, None]
    (prefix, _), _cache = backbone.PaliGemma.llm([tokens, None], mask=mask, positions=jnp.cumsum(valid, axis=1) - 1)
    pooled = jnp.sum(prefix.astype(jnp.float32) * valid[..., None], axis=1)
    pooled /= jnp.maximum(valid.sum(axis=1, keepdims=True), 1)
    return jax.lax.stop_gradient(jnp.concatenate([pooled, observation.state.astype(jnp.float32)], axis=-1))


def scalar_loss(head, features, targets, valid, *, objective="quality", positive_weight=1.0, huber_delta=1.0):
    """Balanced BCE for 0/1; scalar regression for returns. Unknown has no loss.

    Same head, two separately versioned stages. A quality logit is never used
    directly as a Bellman value; the return-trained checkpoint supplies V.
    """
    if objective not in ("quality", "return"):
        raise ValueError("objective must be quality or return")
    prediction = head(features)
    target = jnp.where(valid, targets, 0).astype(jnp.float32)
    if objective == "quality":
        loss = optax.sigmoid_binary_cross_entropy(prediction, target)
        weights = jnp.where(target == 1, positive_weight, 1.0) * valid
    else:
        loss = optax.huber_loss(prediction, target, delta=huber_delta)
        weights = valid.astype(jnp.float32)
    return jnp.sum(jnp.where(valid, loss, 0) * weights) / jnp.maximum(weights.sum(), 1)


def train_step(head, optimizer, features, targets, valid, *, objective="quality", positive_weight=1.0, huber_delta=1.0):
    def objective_fn(model):
        return scalar_loss(
            model,
            features,
            targets,
            valid,
            objective=objective,
            positive_weight=positive_weight,
            huber_delta=huber_delta,
        )

    loss, gradients = nnx.value_and_grad(objective_fn)(head)
    optimizer.update(gradients)
    return loss
