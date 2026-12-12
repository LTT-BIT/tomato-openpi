import sys, time, json, hashlib, os
from pathlib import Path

root = Path(os.environ["RECAP_POLICY_RUN_DIR"])


class LazyReal:
    def __init__(self, ids):
        self.ids = ids
        self.ds = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        if self.ds is None:
            from training_configs.experiments.tomato_sharpa.recap.policy_config import build_config
            from openpi.training.recap_experience_policy import ExperienceDataset

            c = build_config()
            d = c.data.create(c.assets_dirs, c.model)
            self.ds = ExperienceDataset(d, c.model)
        return self.ds[int(self.ids[index])]


def pack(items):
    from openpi.training.data_loader import _collate_fn

    return _collate_fn(items)


def main():
    import numpy as np, torch
    from openpi.training.sampling import epoch_shuffle_indices

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    ids = epoch_shuffle_indices(1236503, seed=42001, num_samples=2048)
    for w in (24, 32):
        loader = torch.utils.data.DataLoader(
            LazyReal(ids),
            batch_size=4,
            collate_fn=pack,
            shuffle=False,
            num_workers=w,
            multiprocessing_context="spawn",
            prefetch_factor=2,
        )
        t = time.perf_counter()
        times = [t]
        print("start workers", w, flush=True)
        for i, x in enumerate(loader, 1):
            assert x["actions"].shape == (4, 50, 58) and np.isfinite(x["actions"]).all()
            if i % 128 == 0:
                times.append(time.perf_counter())
                print(w, i * 4, "frames", round(times[-1] - times[-2], 3), "s", flush=True)
        dt = times[-1] - times[1]
        d = dict(
            workers=w,
            warmup_samples=512,
            measured_samples=1536,
            wall_s=times[-1] - times[0],
            warmup_s=times[1] - times[0],
            steady_s=dt,
            aggregate_fps=1536 / dt,
            seconds_per_32=dt / 48,
            steady_block_fps=[512 / (y - x) for x, y in zip(times[1:], times[2:])],
            row_identity_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
            native_ExperienceDataset=True,
            includes_rgb4_decode_transforms_tokenization_weights_and_IPC=True,
            includes_GPU=False,
            worker_chunk=4,
        )
        (root / f"loader-{w}.json").write_text(json.dumps(d, indent=2))
        print(json.dumps(d), flush=True)


if __name__ == "__main__":
    main()
