from scripts.recap_v3.policy.common32 import *
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from datetime import datetime as dt

assert read(J / "trained.json")["steps"] == 20000
files = sorted(
    list(J.glob("formal-[0-9]*.jsonl")) + list(J.glob("resume-[0-9]*.jsonl")), key=lambda p: int(p.stem.split("-")[-1])
)
rows = {}
for f in files:
    for line in f.read_text().splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            continue
        rows[x["step"]] = x
assert sorted(rows) == list(range(1, 20001))
r = [rows[i] for i in range(1, 20001)]
groups = list(r[0]["groups"])
g = {k: np.array([x["groups"][k] for x in r]) for k in groups}
l = np.array([x["loss"] for x in r])
assert np.isfinite(l).all()
for parts in [
    ["demo", "dagger_policy", "human", "other"],
    ["positive", "negative", "unconditioned"],
    ["seen_positive", "seen_negative", "seen_unconditioned"],
]:
    full = sum(g[k] for k in parts)
    assert (full[:, 2] == 32).all() and np.allclose(full[:, 0] / 32, l, rtol=3e-6, atol=1e-7)


def summarize(lo, hi):
    out = dict(start=lo + 1, end=hi, loss=float(l[lo:hi].mean()))
    for k in groups:
        s, n, t = g[k][lo:hi].sum(axis=0)
        out[k] = float(s / n) if n else None
        out[k + "_loss_sum"] = float(s)
        out[k + "_valid"] = int(n)
        out[k + "_samples"] = int(t)
    return out


bins = [summarize(i, i + 100) for i in range(0, 20000, 100)]
total = summarize(0, 20000)
with (J / "loss-100step.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(bins[0]))
    writer.writeheader()
    writer.writerows(bins)
fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
for ax, names, ttl in zip(
    axes,
    [
        ["loss"],
        ["demo", "dagger_policy", "human", "other"],
        ["positive", "negative", "unconditioned", "dropped"],
        ["seen_positive", "seen_negative", "seen_unconditioned"],
    ],
    [
        "Native training objective",
        "By control source",
        "Published condition and dropped subset",
        "Condition received by the model",
    ],
):
    for name in names:
        y = [b[name] if b[name] is not None else np.nan for b in bins]
        ax.plot(
            [b["end"] for b in bins],
            y,
            label=name + (" (no supervised frames)" if not np.isfinite(y).any() else ""),
            linewidth=1.2,
        )
    ax.legend(ncol=2)
    ax.set(title=ttl, ylabel="Mean loss")
    ax.grid(alpha=0.18)
axes[-1].set_xlabel("Completed optimizer steps (100-step blocks)")
fig.tight_layout()
fig.savefig(J / "loss-curves.png", dpi=165)
plt.close(fig)
checks = []
for step in range(2500, 20001, 2500):
    q = read(J / f"checkpoint-{step}.json")
    assert q == seal(F / str(step))
    checks.append(q)
meta = read(J / "trained.json")
assert meta["coverage"]["sampling/consumed_unique_frames"] == 640000
t0 = dt.fromisoformat(read(J / "approved-launch.json")["time"])
t1 = dt.fromisoformat(meta["time"])
assert sha(V / "frames.parquet") == "cc70887248a02979773d4e09ac21c17c84503183e03eae320bcc2305e8507364"
assert sha(V / "manifest.json") == "e07d2664374f84fe7f015d8627299d90962690bd6355ba9bcf827031b82b1cc8"
assert sha(read(V / "manifest.json")["config"]["norm_file"]) == read(P / "b32_s20000.json")["norm_sha256"]
data = dict(
    status="complete",
    steps=20000,
    global_batch=32,
    elapsed_hours=(t1 - t0).total_seconds() / 3600,
    started=t0.isoformat(),
    finished=t1.isoformat(),
    attempts=[x.stem for x in files],
    training=meta,
    checkpoints=checks,
    loader=[read(J / f"loader-{w}.json") for w in [24, 32]],
    smoke=read(J / "smoke-result.json"),
    totals=total,
    first_100=bins[0],
    last_100=bins[-1],
    dropout_rate=total["dropped_samples"] / (total["positive_samples"] + total["negative_samples"]),
    loss_note="Native global objective includes zeroed rows. All groups use supervised samples only. Dropped is a subset of originally conditioned rows. Empty groups have no average.",
    no_export_or_inference=True,
)
put(J / "final-report.json", data)
put(
    J / "report-sha256.json",
    {
        p.name: sha(p)
        for p in J.iterdir()
        if p.is_file() and p.suffix in {".json", ".jsonl", ".py", ".png", ".csv"} and p.name != "report-sha256.json"
    },
)
print("verified", meta, flush=True)
