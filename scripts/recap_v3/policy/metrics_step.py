import dataclasses
import functools
import logging
import platform
from typing import Any

import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sampling as _sampling
import openpi.training.sharding as sharding
import openpi.training.tracking as tracking
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: (
        tuple[_model.Observation, _model.Actions]
        | tuple[_model.Observation, _model.Actions, at.Float[at.Array, "*b"]]
        | tuple[_model.Observation, _model.Actions, at.Float[at.Array, "*b"], at.Float[at.Array, "*b ah ad"]]
    ),
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        loss_weights: at.Float[at.Array, "*b"] | None = None,
        action_weights: at.Float[at.Array, "*b ah ad"] | None = None,
    ):
        kwargs = {}
        if config.augmentation_seed is not None:
            kwargs["augmentation_rng"] = jax.random.fold_in(jax.random.key(config.augmentation_seed), state.step)
        if action_weights is not None:
            kwargs["action_weights"] = action_weights
        chunked_loss = model.compute_loss(rng, observation, actions, train=True, **kwargs)
        if loss_weights is None:
            return jnp.mean(chunked_loss), chunked_loss
        per_sample = jnp.mean(chunked_loss, axis=tuple(range(1, chunked_loss.ndim)))
        weights = loss_weights.astype(per_sample.dtype)
        return jnp.sum(per_sample * weights) / jnp.sum(weights), per_sample

    train_rng = jax.random.fold_in(rng, state.step)
    action_weights = None
    if len(batch) == 4:
        observation, actions, loss_weights, action_weights = batch
    elif len(batch) == 3:
        observation, actions, loss_weights = batch
    else:
        observation, actions = batch
        loss_weights = None

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, samples), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions, loss_weights, action_weights
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "samples": samples,
        "active": jnp.any(action_weights > 0, axis=(-2, -1)),
        "drop": jax.random.bernoulli(
            jax.random.fold_in(train_rng, 17041), config.model.advantage_condition_dropout, (actions.shape[0],)
        ),
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    return new_state, info
