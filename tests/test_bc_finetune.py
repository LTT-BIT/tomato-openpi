# ruff: noqa: RUF001
"""Real Orbax initialization, adapter preservation and pinned expert normalization, without training."""

import json
from pathlib import Path
import shutil

import flax.nnx as nnx
import flax.traverse_util
import jax
import numpy as np
import orbax.checkpoint as ocp
import pytest
from test_sharpa_dagger_bc import mixture  # noqa: F401
from test_training_ui_bc import preparation  # noqa: F401
from test_training_ui_bc import prepare_at

from openpi.shared import normalize
from openpi.training import bc_finetune as ft
from openpi.training import reproducibility
from scripts import training_ui_config as editor


def tiny_params(model):
    rng = np.random.default_rng(42)
    flat = {"action_in_proj/kernel": rng.normal(size=(58, 4)).astype(np.float32)}
    for suffix, variant, rank in (("", model.paligemma_variant, 16), ("_1", model.action_expert_variant, 32)):
        prefix = "PaliGemma/llm/layers/"
        for base, shape in (
            (f"attn/q_einsum{suffix}/w", (2, 3, 4)),
            (f"mlp{suffix}/gating_einsum", (2, 2, 3, 4)),
            (f"mlp{suffix}/linear", (2, 4, 3)),
        ):
            flat[prefix + base] = rng.normal(size=shape).astype(np.float32)
            if "lora" in variant:
                a = prefix + (base.removesuffix("w") + "lora_a" if base.endswith("/w") else base + "_lora_a")
                flat[a] = rng.normal(size=(*shape[:-1], rank)).astype(np.float32) / 10
                flat[a.removesuffix("_a") + "_b"] = (
                    rng.normal(size=(*shape[:-2], rank, shape[-1])).astype(np.float32) / 10
                )
    return flax.traverse_util.unflatten_dict(flat, sep="/")


def shape_tree(model):
    return {k: v.shape for k, v in flax.traverse_util.flatten_dict(tiny_params(model), sep="/").items()}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def expert_checkpoint(config, directory, method="fullft"):
    config = ft.apply_method(config, method)
    config.data.compute_normalization(config, batch_size=4)
    norm = Path(config.data.assets.assets_dir) / config.data.assets.asset_id
    params = directory / "1/params"
    params.parent.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(str(params), args=ocp.args.PyTreeSave(item={"params": tiny_params(config.model)}))
    asset = params.parent / "assets" / config.data.assets.asset_id
    asset.mkdir(parents=True)
    shutil.copyfile(norm / "norm_stats.json", asset / "norm_stats.json")
    repro = directory / "reproducibility"
    repro.mkdir()
    (repro / "effective_config.json").write_bytes(reproducibility.serialize_config(config))
    (repro / "norm_stats.json").write_bytes(reproducibility.serialize_config(normalize.load(asset)))
    write_json(
        repro / "manifest.json",
        {
            "artifacts": {name: ft.sha(repro / name) for name in ("effective_config.json", "norm_stats.json")},
            "contract": {
                "training": {
                    "data_transforms": {
                        "use_quantile_norm": True,
                        "repack": json.loads(
                            reproducibility.serialize_config(config.data.create_vector_transforms(config.model)[0])
                        ),
                    }
                },
                "code": ft.lora_implementation(),
            },
        },
    )
    return params, config


@pytest.mark.parametrize("method", ft.METHODS)
def test_training_scope(method):
    from openpi.models.pi0_config import Pi0Config
    from training_configs.experiments.tomato_sharpa.baseline.tomato_fr3_sharpa_fullft_v1 import build_config

    config = ft.apply_method(build_config(), method)
    assert isinstance(config.model, Pi0Config)
    vlm, expert = ft.METHODS[method]
    assert (config.model.paligemma_variant, config.model.action_expert_variant) == (vlm, expert)
    predicate = nnx.filterlib.to_predicate(config.freeze_filter)
    param = nnx.Param(np.zeros(1))
    assert predicate(("PaliGemma", "llm", "q_einsum", "w"), param) == (method != "fullft")
    assert predicate(("PaliGemma", "llm", "q_einsum_1", "w"), param) == (method == "dual_lora")
    assert predicate(("PaliGemma", "img", "embedding"), param) == (method != "fullft")
    assert not predicate(("action_out_proj", "kernel"), param)
    assert not predicate(("PaliGemma", "llm", "q_einsum", "lora_a"), param)


@pytest.mark.parametrize("old_method", ft.METHODS)
@pytest.mark.parametrize("new_method", ft.METHODS)
def test_expert_adapters_preserved_across_all_modes(mixture, tmp_path, monkeypatch, old_method, new_method):  # noqa: F811
    config, _ = mixture
    params, old = expert_checkpoint(config, tmp_path / "expert", old_method)
    monkeypatch.setattr(ft, "target_shapes", shape_tree)
    target = ft.apply_method(config, new_method)
    audit = ft.inspect_expert(params, target)
    path = tmp_path / "audit.json"
    write_json(path, audit)
    reference = tiny_params(target.model)
    before = ft.sha(params / "_METADATA")
    loaded = ft.ExpertBCWeightLoader(str(params), str(path), ft.sha(path)).load(reference)
    flat = flax.traverse_util.flatten_dict(loaded, sep="/")
    source = flax.traverse_util.flatten_dict(tiny_params(old.model), sep="/")
    for key, weight in source.items():
        if "lora" in key:
            continue
        a = key.removesuffix("w") + "lora_a" if key.endswith("/w") else key + "_lora_a"
        expected = weight if a not in source else weight + source[a] @ source[a.removesuffix("_a") + "_b"]
        np.testing.assert_allclose(flat[key], expected, rtol=1e-6, atol=1e-6)
    for key, value in flat.items():
        if "lora" in key and key.endswith("_b"):
            np.testing.assert_array_equal(value, 0)
    assert ft.sha(params / "_METADATA") == before


def test_ui_continuation_keeps_original_normalization_and_records_source(mixture, preparation, tmp_path, monkeypatch):  # noqa: F811
    config, _ = mixture
    params, _ = expert_checkpoint(config, tmp_path / "expert")
    monkeypatch.setattr(ft, "target_shapes", shape_tree)
    preparation["values"]["weight_path"] = str(
        params.parent
    )  # The existing path browser may select the step directory.
    preparation["bc"]["training_method"] = "vlm_lora_expert_full"
    result = prepare_at(tmp_path, preparation, "continue")
    ready = editor.source_config(result["module"])
    assert ready.model.paligemma_variant == "gemma_2b_lora"
    assert ready.model.action_expert_variant == "gemma_300m"
    assert isinstance(ready.weight_loader, ft.ExpertBCWeightLoader)
    assert ready.weight_loader.params_path == str(params)
    assert ready.resume is False
    assert result["statistics"] == "已保留专家原统计"
    audit = json.loads(Path(result["initialization"]).read_text())
    assert ft.sha(Path(result["norm_dir"]) / "norm_stats.json") == audit["norm_sha256"]
    assert audit["global_step"] == 0
    assert audit["optimizer"] == "new"
    assert ready.data.preflight(ready)["norm_provenance"] == "verified"
    # A syntactically valid replacement normalization must still be rejected.
    norm = Path(result["norm_dir"]) / "norm_stats.json"
    norm.write_text(norm.read_text() + "\n")
    with pytest.raises(ValueError, match="normalization contract changed"):
        ready.data.preflight(ready)


@pytest.mark.parametrize(
    "bad", ["action_horizon", "image_keys", "semantics", "statistics", "metadata", "projection", "camera_mapping"]
)
def test_reject_incompatible_or_unproven_expert_weights(mixture, tmp_path, monkeypatch, bad):  # noqa: F811
    config, _ = mixture
    params, _ = expert_checkpoint(config, tmp_path / "expert")
    monkeypatch.setattr(ft, "target_shapes", shape_tree)
    repro = params.parent.parent / "reproducibility"
    config_file = repro / "effective_config.json"
    record = json.loads(config_file.read_text())
    if bad == "metadata":
        config_file.unlink()
    elif bad == "statistics":
        norm = next((params.parent / "assets").rglob("norm_stats.json"))
        norm.write_text(norm.read_text().replace('"mean": [', '"mean": [999,', 1))
    elif bad == "camera_mapping":
        manifest_file = repro / "manifest.json"
        manifest = json.loads(manifest_file.read_text())
        mapping = manifest["contract"]["training"]["data_transforms"]["repack"]["fields"]["inputs"][0]["fields"][
            "structure"
        ]
        mapping["observation/left_wrist_image"] = "observation.images.cam1"
        write_json(manifest_file, manifest)
    elif bad == "projection":
        monkeypatch.setattr(ft, "target_shapes", lambda model: {**shape_tree(model), "action_in_proj/kernel": (54, 4)})
    else:
        if bad == "semantics":
            record["fields"]["policy_metadata"]["training_action_semantics"] = "absolute_joint_target"
        else:
            record["fields"]["model"]["fields"][bad] = [] if bad == "image_keys" else 100
        write_json(config_file, record)
        manifest_file = repro / "manifest.json"
        manifest = json.loads(manifest_file.read_text())
        manifest["artifacts"]["effective_config.json"] = ft.sha(config_file)
        write_json(manifest_file, manifest)
    with pytest.raises((ValueError, FileNotFoundError), match="专家|checkpoint|统计|维度"):
        ft.inspect_expert(params, config)


def test_new_base_adapters_have_zero_initial_effect(monkeypatch):
    from openpi.training import weight_loaders

    reference = {
        "w": np.ones((2, 2)),
        "lora_a": jax.ShapeDtypeStruct((2, 2), np.float32),
        "lora_b": jax.ShapeDtypeStruct((2, 2), np.float32),
    }
    monkeypatch.setattr(weight_loaders.PartialCheckpointWeightLoader, "load", lambda _self, _params: reference)
    loaded = ft.BaseBCWeightLoader(common_base()).load(reference)
    np.testing.assert_array_equal(loaded["lora_b"], 0)
    assert isinstance(loaded["lora_a"], jax.ShapeDtypeStruct)


def common_base():
    from training_configs import common

    return common.SERVER_BASE_PARAMS
