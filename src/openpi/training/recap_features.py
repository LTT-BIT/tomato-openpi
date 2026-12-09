"""Executable, resumable cache of actual pretrained VLA observation features."""

from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path

import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np

from openpi.models import model as model_lib
from openpi.models.pi0_config import Pi0Config
from openpi.models.recap_value import encode_observation
from openpi.training.recap import digest
from openpi.training.recap_head import FEATURE_INPUTS
from openpi.training.recap_inputs import ObservationTransform
from openpi.training.recap_inputs import V1Reader
from openpi.training.recap_inputs import observation_batch


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checkpoint_identity(root):
    root = Path(root).resolve(strict=True)
    files = []
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise ValueError("Checkpoint identity must not traverse symlinks")
        if file.is_file():
            files.append(
                {"path": file.relative_to(root).as_posix(), "size": file.stat().st_size, "sha256": digest(file)}
            )
    if not files or not (root / "_METADATA").is_file():
        raise ValueError("Expected a complete Orbax params directory")
    return canonical_hash(files)


def load_backbone(params, model_spec):
    spec = json.loads(Path(model_spec).read_text())
    options = dict(spec["model"])
    options["image_keys"] = tuple(options["image_keys"])
    config = Pi0Config(**options)
    if not config.pi05 or config.action_dim != 58 or config.rtc_max_delay:
        raise ValueError("RECAP v1 requires native canonical58 Pi0.5 with RTC=0")
    # Strict load: missing/mismatched learned leaves cannot become random weights.
    weights = model_lib.restore_params(params, dtype=jnp.bfloat16)
    backbone = config.load(weights, remove_extra_params=False)
    backbone.eval()
    return backbone, config, spec


def extract_features(
    v1,
    params,
    model_spec,
    norm_file,
    output,
    *,
    source_map=None,
    selection=None,
    batch_size=4,
    resume=False,
    checkpoint_batches=32,
):
    """Unconditioned VLM prefix only; no action, feedback or future-frame input.

    A selection JSON is a diagnostic subset, clearly tagged as such. The default
    covers every V1 row. An interrupted output cannot be used as a valid cache.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Positive extraction batch size required")
    if type(checkpoint_batches) is not int or checkpoint_batches <= 0:
        raise ValueError("Positive checkpoint batch interval required")
    output = Path(output).absolute()
    reader = V1Reader(v1, source_map=source_map)
    lock = None
    try:
        for protected in (reader.root.parent.parent, Path(params).resolve()):
            if output.resolve().is_relative_to(protected):
                raise ValueError("Cache output must be outside published inputs/checkpoint")
        if selection is None:
            positions = list(range(len(reader.keys)))
        else:
            selected = json.loads(Path(selection).read_text())["keys"]
            keys = [tuple(k) for k in selected]
            if not keys or len(set(keys)) != len(keys) or any(k not in reader.row_by_key for k in keys):
                raise ValueError("Diagnostic selection requires unique actual V1 UID/frame identities")
            positions = sorted(reader.row_by_key[k] for k in keys)
        identities = [reader.keys[i] for i in positions]
        base_spec = json.loads(Path(model_spec).read_text())
        norm_sha = digest(norm_file)
        backbone_sha = checkpoint_identity(params)
        if output.exists() and not resume:
            raise FileExistsError(output)
        output.mkdir(parents=True, exist_ok=True)
        lock = (output / ".lock").open("a+")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another extractor owns this cache") from exc
        if any(p.is_symlink() for p in output.iterdir()):
            raise ValueError("Cache output must not contain symlinks")
        backbone, config, spec = load_backbone(params, model_spec)
        transform = ObservationTransform(config, norm_file, use_quantiles=spec["use_quantile_norm"])
        preprocessing = {
            "model": asdict(config),
            "use_quantile_norm": spec["use_quantile_norm"],
            "tokenizer_sha256": transform.tokenizer.model_sha256,
            "input_code_sha256": digest(Path(__file__).with_name("recap_inputs.py")),
            "encoder_code_sha256": digest(Path(__file__).parents[1] / "models/recap_value.py"),
        }
        identity = {
            "schema": "recap-observation-features-v2",
            "source_manifest_sha256": reader.fingerprint,
            "backbone_sha256": backbone_sha,
            "norm_sha256": norm_sha,
            "preprocessing_sha256": canonical_hash(preprocessing),
            "preprocessing": preprocessing,
            "selection_sha256": canonical_hash(identities),
            "rows": len(positions),
            "total_v1_rows": len(reader.keys),
            "scope": "full-v1" if selection is None else "diagnostic-subset",
            "inputs": FEATURE_INPUTS,
            "frozen_backbone": True,
            "conditioned": False,
            "model_spec": base_spec,
            "batch_size": batch_size,
        }
        output.mkdir(parents=True, exist_ok=True)
        plan = output / "plan.json"
        progress = output / "progress.json"
        if plan.exists():
            if json.loads(plan.read_text()) != json.loads(json.dumps(identity)):
                raise ValueError("Cache resume identity changed")
            state = json.loads(progress.read_text())
        else:
            if any(p.name != ".lock" for p in output.iterdir()):
                raise ValueError("Cache output is not empty")
            plan.write_text(json.dumps(identity, indent=2))
            state = {"completed_rows": 0, "chunks": []}
            progress.write_text(json.dumps(state))
        proof_path = output / "source_proof.json"
        old_proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
        for path, proof in old_proof.items():
            if digest(path) != proof["sha256"]:
                raise ValueError("Cache source changed since previous extraction")
        done = state["completed_rows"]
        if done < 0 or done > len(positions):
            raise ValueError("Invalid cache progress")
        features_path = output / "features.npy"
        features = np.load(features_path, mmap_mode="r+") if features_path.exists() else None
        if done and features is None:
            raise ValueError("Missing completed feature payload")
        offset = 0
        for chunk in state["chunks"]:
            if chunk["start"] != offset or chunk["end"] > done or chunk["end"] <= offset:
                raise ValueError("Invalid completed chunk coverage")
            actual = hashlib.sha256(np.asarray(features[offset : chunk["end"]]).tobytes()).hexdigest()
            if actual != chunk["sha256"]:
                raise ValueError("Completed feature chunk changed")
            offset = chunk["end"]
        if offset != done:
            raise ValueError("Incomplete cache progress proof")
        encoder = nnx.jit(encode_observation)
        for start in range(done, len(positions), batch_size):
            indices = positions[start : start + batch_size]
            raw = reader.observations(indices, config.image_keys)
            samples = [transform(r) for r in raw]
            count = len(samples)
            samples += [samples[-1]] * (batch_size - count)
            observation, _ = observation_batch(samples)
            encoded = np.asarray(encoder(backbone, observation))[:count]
            if not np.isfinite(encoded).all():
                raise FloatingPointError("Non-finite actual VLA features")
            if features is None:
                features = np.lib.format.open_memmap(
                    features_path, mode="w+", dtype=np.float32, shape=(len(positions), encoded.shape[1])
                )
            if features.shape != (len(positions), encoded.shape[1]):
                raise ValueError("Cache feature shape changed")
            features[start : start + count] = encoded
            state["completed_rows"] = start + count
            state["chunks"].append(
                {
                    "start": start,
                    "end": start + count,
                    "sha256": hashlib.sha256(encoded.astype(np.float32).tobytes()).hexdigest(),
                }
            )
            checkpoint_due = len(state["chunks"]) % checkpoint_batches == 0 or start + count == len(positions)
            if checkpoint_due:
                features.flush()
                proof_tmp = output / "source_proof.tmp"
                proof_tmp.write_text(json.dumps({**old_proof, **reader.source_proof()}, indent=2))
                proof_tmp.replace(proof_path)
                temporary = output / "progress.tmp"
                temporary.write_text(json.dumps(state))
                temporary.replace(progress)
                print(json.dumps({"cache_rows": start + count, "total": len(positions)}), flush=True)
        np.save(output / "episode_uid.npy", np.asarray([k[0] for k in identities], dtype=str))
        np.save(output / "source_frame_index.npy", np.asarray([k[1] for k in identities], dtype=np.int64))
        # Resume can skip completed batches; revalidate previously-used inputs too.
        proof_path = output / "source_proof.json"
        old_proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
        for path, proof in old_proof.items():
            if digest(path) != proof["sha256"]:
                raise ValueError("Cache source changed since previous extraction")
        proof = {**old_proof, **reader.source_proof()}
        proof_path.write_text(json.dumps(proof, indent=2))
        metadata = {
            **identity,
            "feature_sha256": digest(features_path),
            "files": {
                name: digest(output / name)
                for name in ("features.npy", "episode_uid.npy", "source_frame_index.npy", "source_proof.json")
            },
        }
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
        (output / "_SUCCESS").write_text(json.dumps({"metadata_sha256": digest(output / "metadata.json")}))
        return metadata
    finally:
        reader.close()
        if lock is not None:
            lock.close()
