"""Offline Gate-1 evaluator: 4-view Action->Vision attention + counterfactual action sensitivity.

Evaluates one or two JAX Pi0/Pi05 four-view checkpoints (`--baseline` vs `--candidate`) on a
fixed set of real harvest (clean + right-wrist occluded) and non-harvest frames without
modifying model weights or source model code.

Metrics computed per checkpoint:
  1. Action-Expert -> 4-View Vision Attention Share (`base_0_rgb`, `left_wrist_0_rgb`,
     `right_wrist_0_rgb`, `interaction_0_rgb`, 256 patch tokens each) + 16x16 heatmaps.
  2. Counterfactual Action Sensitivity (with identical fixed flow-matching noise):
       - `right_occ_drift_l1`: ||a(right_occ, mask=True) - a(clean)||_1 (lower = better occlusion resilience)
       - `roi_occ_drift_l1`:   ||a(roi_occ,   mask=True) - a(clean)||_1 (higher = real causal reliance on 4th ROI)
       - `clean_gt_l1` / `right_occ_gt_l1`: L1 vs ground-truth actions on clean & right-occluded inputs.
  3. Non-harvest stage preservation (`pickup / adjust / return` clean GT action L1).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import einops
import flax.linen as nn
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import gemma as _gemma
from openpi.models import lora as _lora
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_config as _pi0_config
from openpi.shared import normalize as _normalize
from openpi.subtasks.rgb100 import IMAGE_KEYS
from openpi.subtasks.tomato_in_hand import ACTION_PROMPTS
from openpi.training.harvest_wrist_occlusion import _sample_synthetic_occluder

VIEW_LABELS = ("head", "left_wrist", "right_wrist", "4th_ROI")


def _expert_name(base: str, expert_idx: int) -> str:
    return base if expert_idx == 0 else f"{base}_{expert_idx}"


class _ProbingAttention(nn.Module):
    """Exact mirror of `gemma.Attention` that sows mean Action->Vision attention mass."""

    configs: tuple[_gemma.Config, ...]
    num_vision_tokens: int

    @nn.compact
    def __call__(self, xs, positions, attn_mask, kv_cache):
        dtype = next(x.dtype for x in xs if x is not None)
        qkvs = []
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is None:
                continue
            if config.num_kv_heads == config.num_heads:
                qkv_einsum = _lora.Einsum(
                    shape=(3, config.num_heads, config.width, config.head_dim),
                    name=_expert_name("qkv_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                    lora_config=config.lora_configs.get("attn"),
                )
                qkvs.append(qkv_einsum("BSD,3KDH->3BSKH", x))
            else:
                q_einsum = _lora.Einsum(
                    shape=(config.num_heads, config.width, config.head_dim),
                    name=_expert_name("q_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                    lora_config=config.lora_configs.get("attn"),
                )
                q = q_einsum("BTD,NDH->BTNH", x)
                kv_einsum = _lora.Einsum(
                    shape=(2, config.num_kv_heads, config.width, config.head_dim),
                    name=_expert_name("kv_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                    lora_config=config.lora_configs.get("attn"),
                )
                k, v = kv_einsum("BSD,2KDH->2BSKH", x)
                qkvs.append((q, k, v))

        q, k, v = (jnp.concatenate(y, axis=1) for y in zip(*qkvs, strict=True))
        q = _gemma._apply_rope(q, positions=positions)  # noqa: SLF001
        q *= self.configs[0].head_dim ** -0.5
        k = _gemma._apply_rope(k, positions=positions)  # noqa: SLF001

        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            k = jnp.concatenate([cache_k, k], axis=1)
            v = jnp.concatenate([cache_v, v], axis=1)

        q = einops.rearrange(q, "B T (K G) H -> B T K G H", K=self.configs[0].num_kv_heads)
        logits = jnp.einsum("BTKGH,BSKH->BKGTS", q, k, preferred_element_type=jnp.float32)
        big_neg = -2.3819763e38
        masked_logits = jnp.where(attn_mask[:, :, None, :, :], logits, big_neg)
        probs = jax.nn.softmax(masked_logits, axis=-1)

        vision_probs = jnp.mean(probs[..., : self.num_vision_tokens], axis=(1, 2, 3))
        self.sow("intermediates", "vision_attn", vision_probs)

        probs_cast = probs.astype(dtype)
        encoded = jnp.einsum("BKGTS,BSKH->BTKGH", probs_cast, v)
        encoded = einops.rearrange(encoded, "B T K G H -> B T (K G) H")

        out = []
        start = 0
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                end = start + x.shape[1]
                out_einsum = _lora.Einsum(
                    shape=(config.num_heads, config.head_dim, config.width),
                    name=_expert_name("attn_vec_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=(-3, -2), out_axis=-1),
                    lora_config=config.lora_configs.get("attn"),
                )
                out.append(out_einsum("BTNH,NHD->BTD", encoded[:, start:end]))
                start = end
            else:
                out.append(None)
        return out, (k, v)


class _ProbingBlock(nn.Module):
    """Exact mirror of `gemma.Block` using `_ProbingAttention` (identical param tree names)."""

    configs: tuple[_gemma.Config, ...]
    num_vision_tokens: int

    @nn.compact
    def __call__(self, xs, kv_cache, positions, attn_mask, adarms_cond):
        attn = _ProbingAttention(configs=self.configs, num_vision_tokens=self.num_vision_tokens, name="attn")
        pre_attn, gates = [], []
        for i, x in enumerate(xs):
            if x is not None:
                normed, gate = _gemma.RMSNorm(name=_expert_name("pre_attention_norm", i))(x, adarms_cond[i])
                pre_attn.append(normed)
                gates.append(gate)
            else:
                pre_attn.append(None)
                gates.append(None)

        post_attn, kv_cache = attn(pre_attn, positions, attn_mask, kv_cache)
        xs = [_gemma._gated_residual(x, y, gate) for x, y, gate in zip(xs, post_attn, gates, strict=True)]  # noqa: SLF001

        out, gates = [], []
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                normed, gate = _gemma.RMSNorm(name=_expert_name("pre_ffw_norm", i))(x, adarms_cond[i])
                ffw_out = _lora.FeedForward(
                    features=config.width,
                    hidden_dim=config.mlp_dim,
                    name=_expert_name("mlp", i),
                    lora_config=config.lora_configs.get("ffn"),
                )(normed)
                out.append(ffw_out)
                gates.append(gate)
            else:
                out.append(None)
                gates.append(None)

        xs = [_gemma._gated_residual(x, y, gate) for x, y, gate in zip(xs, out, gates, strict=True)]  # noqa: SLF001
        return xs, kv_cache


def aggregate_four_view_attention(
    layer_vision_attn: np.ndarray,
    *,
    num_views: int = 4,
    tokens_per_view: int = 256,
) -> dict[str, np.ndarray]:
    """Aggregate `[L, B, num_views * tokens_per_view]` attention mass into view shares & 16x16 heatmaps."""
    arr = np.asarray(layer_vision_attn, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != num_views * tokens_per_view:
        raise ValueError(f"Expected [L, B, {num_views * tokens_per_view}], got {arr.shape}")
    side = math.isqrt(tokens_per_view)
    if side * side != tokens_per_view:
        raise ValueError(f"tokens_per_view={tokens_per_view} must be a perfect square")

    by_view = arr.reshape(arr.shape[0], arr.shape[1], num_views, tokens_per_view)
    per_layer_raw = by_view.sum(axis=-1)
    per_layer_denom = np.maximum(per_layer_raw.sum(axis=-1, keepdims=True), 1e-12)
    per_layer_share = per_layer_raw / per_layer_denom

    mean_patch = by_view.mean(axis=0)
    mean_raw = mean_patch.sum(axis=-1)
    view_share = mean_raw / np.maximum(mean_raw.sum(axis=-1, keepdims=True), 1e-12)
    heatmaps = mean_patch.reshape(arr.shape[1], num_views, side, side)
    return {
        "view_share": view_share,
        "per_layer_view_share": per_layer_share,
        "patch_heatmaps": heatmaps,
        "total_vision_mass": mean_raw.sum(axis=-1),
    }


def extract_action_vision_attention(
    model: _pi0.Pi0,
    observation: _model.Observation,
    *,
    timesteps: tuple[float, ...] = (0.8, 0.5, 0.2),
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Run read-only Action-Expert forward passes and extract 4-view attention shares & 16x16 heatmaps."""
    image_keys = getattr(model, "image_keys", _model.IMAGE_KEYS)
    obs = _model.preprocess_observation(None, observation, train=False, image_keys=image_keys)
    batch_size = obs.state.shape[0]

    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs)
    prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
    prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=prefix_positions)

    prompt_len = obs.tokenized_prompt.shape[1] if obs.tokenized_prompt is not None else 0
    num_vision_tokens = int(prefix_tokens.shape[1] - prompt_len)
    tokens_per_view = num_vision_tokens // len(image_keys)

    llm_params = nnx.state(model.PaliGemma.llm, nnx.Param).to_pure_dict()
    llm_module = model.PaliGemma.llm.module
    layers_params = llm_params["layers"]
    depth = llm_module.configs[0].depth
    block_mod = _ProbingBlock(configs=tuple(llm_module.configs), num_vision_tokens=num_vision_tokens)

    noise = jax.random.normal(jax.random.key(seed), (batch_size, model.action_horizon, model.action_dim))
    collected = []
    for t_val in timesteps:
        timestep = jnp.full((batch_size,), float(t_val), dtype=jnp.float32)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(obs, noise, timestep)
        suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_to_suffix = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_to_suffix, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

        xs = [None, suffix_tokens]
        step_layers = []
        for layer_idx in range(depth):
            layer_p = jax.tree.map(lambda a, i=layer_idx: a[i], layers_params)
            layer_kv = jax.tree.map(lambda a, i=layer_idx: a[i], kv_cache)
            (xs, _), mutated = block_mod.apply(
                {"params": layer_p},
                xs,
                layer_kv,
                positions,
                full_attn_mask[:, None, :, :],
                [None, adarms_cond],
                mutable=["intermediates"],
            )
            step_layers.append(np.asarray(mutated["intermediates"]["attn"]["vision_attn"][0], dtype=np.float32))
        collected.append(np.stack(step_layers, axis=0))

    mean_layer_attn = np.mean(np.stack(collected, axis=0), axis=0)
    return aggregate_four_view_attention(
        mean_layer_attn,
        num_views=len(image_keys),
        tokens_per_view=tokens_per_view,
    )


def make_occluded_observation(
    observation: _model.Observation,
    view_key: str,
    *,
    seed: int = 1234,
) -> _model.Observation:
    """Replace one view with a neutral low-frequency physical occluder while KEEPING image_mask=True."""
    rng = np.random.default_rng(seed)
    imgs = dict(observation.images)
    src = np.asarray(imgs[view_key])
    occluded = np.empty_like(src)
    for b in range(src.shape[0]):
        src_u8 = np.clip((src[b] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        veil_u8 = _sample_synthetic_occluder(rng, src.shape[1], src.shape[2], source_img=src_u8)
        occluded[b] = veil_u8.astype(np.float32) / 127.5 - 1.0
    imgs[view_key] = jnp.asarray(occluded, dtype=imgs[view_key].dtype)
    masks = dict(observation.image_masks)
    masks[view_key] = jnp.ones_like(masks[view_key], dtype=jnp.bool_)
    return dataclasses.replace(observation, images=imgs, image_masks=masks)


def compute_counterfactual_metrics(
    model: _pi0.Pi0,
    observation: _model.Observation,
    *,
    gt_actions: np.ndarray | None = None,
    num_steps: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare clean vs right-wrist occluded vs 4th-ROI occluded actions with fixed flow noise."""
    batch_size = observation.state.shape[0]
    fixed_noise = jax.random.normal(jax.random.key(seed), (batch_size, model.action_horizon, model.action_dim))
    rng = jax.random.key(seed + 1)

    obs_right_occ = make_occluded_observation(observation, "right_wrist_0_rgb", seed=seed + 101)
    obs_roi_occ = make_occluded_observation(observation, "interaction_0_rgb", seed=seed + 202)

    a_clean = np.asarray(model.sample_actions(rng, observation, num_steps=num_steps, noise=fixed_noise), dtype=np.float32)
    a_r_occ = np.asarray(model.sample_actions(rng, obs_right_occ, num_steps=num_steps, noise=fixed_noise), dtype=np.float32)
    a_i_occ = np.asarray(model.sample_actions(rng, obs_roi_occ, num_steps=num_steps, noise=fixed_noise), dtype=np.float32)

    result: dict[str, Any] = {
        "right_occ_drift_l1": float(np.mean(np.abs(a_r_occ - a_clean))),
        "roi_occ_drift_l1": float(np.mean(np.abs(a_i_occ - a_clean))),
        "per_sample_right_drift_l1": np.mean(np.abs(a_r_occ - a_clean), axis=(1, 2)).tolist(),
        "per_sample_roi_drift_l1": np.mean(np.abs(a_i_occ - a_clean), axis=(1, 2)).tolist(),
    }
    if gt_actions is not None:
        gt = np.asarray(gt_actions, dtype=np.float32)
        result["clean_gt_l1"] = float(np.mean(np.abs(a_clean - gt)))
        result["right_occ_gt_l1"] = float(np.mean(np.abs(a_r_occ - gt)))
        result["roi_occ_gt_l1"] = float(np.mean(np.abs(a_i_occ - gt)))
    return result


def render_attention_overlay_sheet(
    images_u8: list[dict[str, np.ndarray]],
    baseline_attn: dict[str, np.ndarray],
    candidate_attn: dict[str, np.ndarray] | None,
    row_labels: list[str],
    out_path: Path,
) -> None:
    """Render side-by-side 4-view 16x16 attention overlays for visual Gate-1 verification."""
    tile_size, hdr_h, top_h = 224, 24, 34
    blocks = 2 if candidate_attn is not None else 1
    rows = len(images_u8) * blocks
    canvas = np.full((top_h + rows * (tile_size + hdr_h), 4 * tile_size, 3), 24, dtype=np.uint8)
    title = (
        "Gate-1 4-View Attention Overlay (Baseline vs Candidate)"
        if candidate_attn is not None
        else "Gate-1 4-View Attention Overlay"
    )
    cv2.putText(canvas, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

    def _overlay(rgb: np.ndarray, hmap: np.ndarray, share: float, vname: str) -> np.ndarray:
        norm = hmap / max(float(hmap.max()), 1e-8)
        up = cv2.resize(norm.astype(np.float32), (tile_size, tile_size), interpolation=cv2.INTER_CUBIC)
        heat_bgr = cv2.applyColorMap(np.clip(up * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        tile = cv2.addWeighted(rgb, 0.58, heat_rgb, 0.42, 0.0)
        cv2.rectangle(tile, (0, 0), (tile_size, 20), (0, 0, 0), -1)
        cv2.putText(tile, f"{vname}: {share * 100:.1f}%", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        return tile

    r = 0
    for idx, imgs in enumerate(images_u8):
        entries = [("BASE", baseline_attn)] + ([("CAND", candidate_attn)] if candidate_attn is not None else [])
        for tag, attn in entries:
            y0 = top_h + r * (tile_size + hdr_h)
            shares = attn["view_share"][idx]
            hdr = (
                f"[{tag}] {row_labels[idx]} | head={shares[0] * 100:.1f}% L={shares[1] * 100:.1f}% "
                f"R={shares[2] * 100:.1f}% 4th={shares[3] * 100:.1f}%"
            )
            cv2.putText(canvas, hdr, (8, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 230, 120), 1, cv2.LINE_AA)
            for c, (k, vname) in enumerate(zip(IMAGE_KEYS, VIEW_LABELS, strict=True)):
                tile = _overlay(imgs[k], attn["patch_heatmaps"][idx, c], float(shares[c]), vname)
                canvas[y0 + hdr_h : y0 + hdr_h + tile_size, c * tile_size : (c + 1) * tile_size] = tile
            r += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def load_pi05_four_view_checkpoint(checkpoint_dir: Path) -> _pi0.Pi0:
    params_path = checkpoint_dir / "params" if (checkpoint_dir / "params").is_dir() else checkpoint_dir
    model_cfg = _pi0_config.Pi0Config(
        pi05=True,
        dtype="bfloat16",
        action_dim=58,
        action_horizon=50,
        max_token_len=256,
        discrete_state_input=True,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        image_keys=IMAGE_KEYS,
    )
    params = _model.restore_params(str(params_path), restore_type=jax.Array)
    model = model_cfg.load(params)
    model.eval()
    return model


def _build_eval_batch(
    dataset_root: Path,
    norm_stats_dir: Path,
    *,
    num_harvest_clean: int,
    num_non_harvest: int,
    seed: int,
):
    """Sample fixed harvest + non-harvest frames from a four-view LeRobot dataset."""
    from openpi import transforms as _transforms
    from openpi.models import tokenizer as _tokenizer
    from openpi.policies.fr3_sharpa_crop_policy import Fr3SharpaCropInputs
    from openpi.training import config as _cfg
    from openpi.training import data_loader as _dl

    norm_stats = _normalize.load(str(norm_stats_dir))
    repack = _transforms.RepackTransform(
        {
            "observation/image": "observation.images.cam0",
            "observation/left_wrist_image": "observation.images.cam2",
            "observation/right_wrist_image": "observation.images.cam1",
            "observation/interaction_image": "observation.images.interaction",
            "observation/interaction_valid": "observation.interaction_available",
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        }
    )
    mask = _transforms.make_bool_mask(7, -22, 7, -22)
    pre_tok = _transforms.compose(
        [
            repack,
            Fr3SharpaCropInputs(model_type=_model.ModelType.PI05),
            _transforms.DeltaActions(mask),
            _transforms.Normalize(norm_stats, use_quantiles=True),
            _transforms.ResizeImages(224, 224),
        ]
    )
    post_tok = _transforms.compose(
        [
            _transforms.TokenizePrompt(_tokenizer.PaligemmaTokenizer(256), discrete_state_input=True),
            _transforms.PadStatesAndActions(58),
        ]
    )

    data_cfg = _cfg.DataConfig(
        repo_id="eval_local",
        action_sequence_keys=("action",),
        action_hz=30,
        video_backend="pyav",
        prompt_from_task=True,
        lerobot_datasets=(_cfg.LeRobotDatasetSpec(repo_id="eval_local", root=str(dataset_root), weight=1.0),),
    )
    model_cfg = _pi0_config.Pi0Config(
        pi05=True, action_dim=58, action_horizon=50, max_token_len=256, image_keys=IMAGE_KEYS
    )
    ds = _dl.create_torch_dataset(data_cfg, 50, model_cfg)
    rng = np.random.default_rng(seed)
    idxs = rng.permutation(len(ds))

    harvest_items, non_harvest_items = [], []
    for i in idxs:
        raw = ds[int(i)]
        prompt = raw.get("prompt", "")
        if prompt == ACTION_PROMPTS["harvest"] and len(harvest_items) < num_harvest_clean:
            harvest_items.append((int(i), raw))
        elif prompt != ACTION_PROMPTS["harvest"] and len(non_harvest_items) < num_non_harvest:
            non_harvest_items.append((int(i), raw))
        if len(harvest_items) >= num_harvest_clean and len(non_harvest_items) >= num_non_harvest:
            break

    def _collate(items):
        raw_imgs, labels, obs_list, act_list = [], [], [], []
        for idx, raw in items:
            mid = pre_tok(raw)
            raw_imgs.append({k: np.asarray(mid["image"][k], dtype=np.uint8) for k in IMAGE_KEYS})
            labels.append(f"idx={idx}")
            done = post_tok(mid)
            obs_list.append(done)
            act_list.append(done["actions"])
        batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs, axis=0)), *obs_list)
        obs = _model.Observation.from_dict(batch)
        return obs, np.stack(act_list, axis=0), raw_imgs, labels

    return _collate(harvest_items), _collate(non_harvest_items)


def evaluate_checkpoint(
    model: _pi0.Pi0,
    harvest_obs: _model.Observation,
    harvest_gt: np.ndarray,
    non_harvest_obs: _model.Observation,
    non_harvest_gt: np.ndarray,
    *,
    num_steps: int = 10,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    harvest_occ_obs = make_occluded_observation(harvest_obs, "right_wrist_0_rgb", seed=seed + 101)
    attn_clean = extract_action_vision_attention(model, harvest_obs, seed=seed)
    attn_occ = extract_action_vision_attention(model, harvest_occ_obs, seed=seed)
    cf_harvest = compute_counterfactual_metrics(model, harvest_obs, gt_actions=harvest_gt, num_steps=num_steps, seed=seed)

    fixed_noise = jax.random.normal(
        jax.random.key(seed), (non_harvest_obs.state.shape[0], model.action_horizon, model.action_dim)
    )
    a_non = np.asarray(
        model.sample_actions(jax.random.key(seed + 1), non_harvest_obs, num_steps=num_steps, noise=fixed_noise),
        dtype=np.float32,
    )
    non_harvest_l1 = float(np.mean(np.abs(a_non - non_harvest_gt)))

    summary = {
        "harvest_clean_view_share": {
            name: float(attn_clean["view_share"][:, i].mean()) for i, name in enumerate(VIEW_LABELS)
        },
        "harvest_right_occ_view_share": {
            name: float(attn_occ["view_share"][:, i].mean()) for i, name in enumerate(VIEW_LABELS)
        },
        "harvest_counterfactual": cf_harvest,
        "non_harvest_clean_gt_l1": non_harvest_l1,
    }
    return summary, attn_clean, attn_occ


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline checkpoint dir (e.g. in_hand204 step 15000)")
    parser.add_argument("--candidate", type=Path, default=None, help="Candidate checkpoint dir (e.g. in_hand209_wrist_occ)")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Four-view b_coarse dataset root")
    parser.add_argument("--norm-stats-dir", type=Path, required=True, help="Directory containing norm_stats.json")
    parser.add_argument("--num-harvest", type=int, default=20)
    parser.add_argument("--num-non-harvest", type=int, default=10)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-out", type=Path, default=Path("gate1_attention_report.json"))
    parser.add_argument("--heatmap-out", type=Path, default=Path("gate1_attention_overlays.png"))
    args = parser.parse_args()

    (h_obs, h_gt, h_imgs, h_labels), (nh_obs, nh_gt, _, _) = _build_eval_batch(
        args.dataset_root,
        args.norm_stats_dir,
        num_harvest_clean=args.num_harvest,
        num_non_harvest=args.num_non_harvest,
        seed=args.seed,
    )

    print(f"Loading baseline: {args.baseline}")
    base_model = load_pi05_four_view_checkpoint(args.baseline)
    base_summary, _base_clean_attn, base_occ_attn = evaluate_checkpoint(
        base_model, h_obs, h_gt, nh_obs, nh_gt, num_steps=args.num_steps, seed=args.seed
    )
    report: dict[str, Any] = {"baseline": base_summary}

    cand_occ_attn = None
    if args.candidate is not None:
        print(f"Loading candidate: {args.candidate}")
        cand_model = load_pi05_four_view_checkpoint(args.candidate)
        cand_summary, _cand_clean_attn, cand_occ_attn = evaluate_checkpoint(
            cand_model, h_obs, h_gt, nh_obs, nh_gt, num_steps=args.num_steps, seed=args.seed
        )
        report["candidate"] = cand_summary
        b_occ_r = base_summary["harvest_right_occ_view_share"]["right_wrist"]
        c_occ_r = cand_summary["harvest_right_occ_view_share"]["right_wrist"]
        b_occ_alt = (
            base_summary["harvest_right_occ_view_share"]["4th_ROI"]
            + base_summary["harvest_right_occ_view_share"]["left_wrist"]
        )
        c_occ_alt = (
            cand_summary["harvest_right_occ_view_share"]["4th_ROI"]
            + cand_summary["harvest_right_occ_view_share"]["left_wrist"]
        )
        b_drift = base_summary["harvest_counterfactual"]["right_occ_drift_l1"]
        c_drift = cand_summary["harvest_counterfactual"]["right_occ_drift_l1"]
        report["gate1_checks"] = {
            "right_wrist_occ_share_decreased": c_occ_r < b_occ_r,
            "alt_views_occ_share_increased": c_occ_alt > b_occ_alt,
            "right_occ_action_drift_reduced": c_drift < b_drift,
            "delta_right_occ_share": c_occ_r - b_occ_r,
            "delta_alt_views_occ_share": c_occ_alt - b_occ_alt,
            "delta_right_occ_drift_l1": c_drift - b_drift,
        }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2))
    occ_imgs = []
    rng = np.random.default_rng(args.seed + 101)
    for item in h_imgs[:6]:
        cp = dict(item)
        cp["right_wrist_0_rgb"] = _sample_synthetic_occluder(rng, 224, 224, source_img=item["right_wrist_0_rgb"])
        occ_imgs.append(cp)
    render_attention_overlay_sheet(occ_imgs, base_occ_attn, cand_occ_attn, h_labels[:6], args.heatmap_out)
    print(json.dumps(report, indent=2))
    print(f"Saved report -> {args.report_out} | overlays -> {args.heatmap_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
