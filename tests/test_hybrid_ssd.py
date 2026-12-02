"""Independent recurrent reference for JAX SSD at coefficient and action lengths."""
# ruff: noqa: PLC0415, N803, N806, N812

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models.mamba3 import core


def ssd_scan(x, q, k, adt, scale, skip, d):
    """Independent state-space recurrence, not the production triangular SSD."""
    state = jnp.zeros((x.shape[0], x.shape[2], x.shape[3], k.shape[-1]), jnp.float32)

    def step(carry, inputs):
        xt, qt, kt, at, st, diag = inputs
        decayed = jnp.exp(at)[..., None, None] * carry
        yt = jnp.einsum("bhn,bhpn->bhp", qt, decayed, precision=jax.lax.Precision.HIGHEST) + (diag + d)[..., None] * xt
        return decayed + st[..., None, None] * xt[..., :, None] * kt[..., None, :], yt

    _, result = jax.lax.scan(step, state, tuple(jnp.swapaxes(v, 0, 1) for v in (x, q, k, adt, scale, skip)))
    return jnp.swapaxes(result, 0, 1)


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("length", [1, 7, 50, 65])
def test_ssd_independent_forward_grad_jit_and_batch(batch, length):
    keys = jax.random.split(jax.random.key(42), 7)
    x = jax.random.normal(keys[0], (batch, length, 2, 3)) * 0.3
    q = jax.random.normal(keys[1], (batch, length, 2, 4)) * 0.3
    k = jax.random.normal(keys[2], q.shape) * 0.3
    adt = -jax.random.uniform(keys[3], (batch, length, 2)) * 0.2 - 0.01
    scale = jax.random.uniform(keys[4], adt.shape) * 0.1
    skip = jax.random.normal(keys[5], adt.shape) * 0.1
    d = jax.random.uniform(keys[6], (2,))
    args = (x, q, k, adt, scale, skip, d)

    def actual(*xs):
        return core.ssd_forward(*xs, chunk_size=64)[0]

    expected = ssd_scan(*args)
    np.testing.assert_allclose(actual(*args), expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(jax.jit(actual)(*args), expected, rtol=1e-4, atol=1e-5)
    for i in range(batch):
        single = (*tuple(v[i : i + 1] for v in args[:-1]), d)
        np.testing.assert_allclose(actual(*single), expected[i : i + 1], rtol=1e-4, atol=1e-5)
    g_actual = jax.grad(lambda *xs: (actual(*xs) ** 2).sum(), argnums=tuple(range(7)))(*args)
    g_reference = jax.grad(lambda *xs: (ssd_scan(*xs) ** 2).sum(), argnums=tuple(range(7)))(*args)
    for a, b in zip(g_actual, g_reference, strict=True):
        assert np.isfinite(a).all()
        assert np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-8) <= 1e-3
    # Internal multi-chunk padding does not alter H=50 outputs.
    padded = (*tuple(jnp.pad(v, ((0, 0), (0, 128 - length), *(((0, 0),) * (v.ndim - 2)))) for v in args[:-1]), d)
    np.testing.assert_allclose(actual(*padded)[:, :length], expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("length", [7, 50])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_mamba_expert_precision_and_length(length, dtype):
    from flax import nnx

    from openpi.models.mamba3.action_expert import MambaActionExpert
    from openpi.models.mamba3.config import Mamba3Config

    config = Mamba3Config(hidden_size=32, state_size=8, head_dim=8, dtype=dtype)
    model = MambaActionExpert(config, 58, 1, 64, 64, rngs=nnx.Rngs(42))
    graph, params = nnx.split(model)
    x = jax.random.normal(jax.random.key(3), (1, length, 58))
    condition = jax.random.normal(jax.random.key(4), (1, 32))

    def objective(state):
        m = nnx.merge(graph, state)
        y = m(x, jnp.ones(1) * 0.5, m.prepare_condition(condition))
        return jnp.mean((y - 0.2) ** 2), y

    (loss, y), grads = jax.jit(jax.value_and_grad(objective, has_aux=True))(params)
    assert y.shape == (1, length, 58)
    assert np.isfinite(loss)
    assert all(np.isfinite(v).all() for v in jax.tree.leaves(grads))
    assert sum(float(jnp.sum(v**2)) for v in jax.tree.leaves(grads)) > 0
