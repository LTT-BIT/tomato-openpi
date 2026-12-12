from scripts.recap_v3.value.common import *
import pyarrow as pa
from openpi.training.recap_experience_policy import load_experience
from openpi.training.recap_td import plan_td

BASE.mkdir(parents=True, exist_ok=False)
(BASE / "evaluation-spec.json").write_bytes(
    (CODE / "training_configs/experiments/tomato_sharpa/recap/v3_evaluation_spec.json").read_bytes()
)
# Seal v1 and v2 before writing any v3 data. No mutations under the protected roots.
protected = {str(p.resolve()): sha(p) for root in [V1, V2] for p in root.rglob("*") if p.is_file()}
put(BASE / "protected-before.json", protected)
meta, t = load_experience(CACHE / "inputs")
reward = np.asarray(t["reward"], np.float64)
counts = np.asarray(t["takeover_count"])
uid = np.asarray(t["episode_uid"])
terminal = np.asarray(t["terminal"], bool)
assert np.allclose(reward[~terminal], (-1 - 150 * counts[~terminal]) / 9672, rtol=0, atol=1e-15)
assert np.all(reward[terminal] == 0)
g = discounted_mc(reward, terminal)
assert np.isfinite(g).all() and np.array_equal(g[terminal], np.zeros(terminal.sum()))
# Independent explicit discounted sums on predetermined sample rows.
rng = np.random.default_rng(20261211)
checks = rng.choice(len(t), 300, replace=False)
maxerr = 0.0
ends = np.flatnonzero(terminal)
for i in checks:
    end = ends[np.searchsorted(ends, i)]
    explicit = float(np.dot(GAMMA ** np.arange(end - i + 1), reward[i : end + 1]))
    maxerr = max(maxerr, abs(explicit - g[i]))
assert maxerr < 1e-12
m = json.loads(json.dumps(meta))
m["config"]["discount_per_step"] = GAMMA
m["config"]["discount_per_second"] = GAMMA**30
m["config"]["head"]["target"] = "discounted_monte_carlo_no_bootstrap"
m["config"]["MC_bootstrap"] = False
m["config"]["head"].update(
    early_stop_patience=10, learning_rate=1e-4 / 3, weight_decay=0.01, dropout=0.2, input_dim=2112
)
t = t.set_column(t.column_names.index("return_target"), "return_target", pa.array(g))
td = plan_td(uid, reward, terminal, np.asarray(t["break_after"], bool), gamma=GAMMA, steps=50)
for name, arr in [
    ("td_reward_return", td.reward_return),
    ("td_bootstrap_index", td.bootstrap_index),
    ("td_bootstrap_discount", td.bootstrap_discount),
    ("td_horizon", td.horizon),
    ("td_valid", td.valid),
]:
    t = t.set_column(t.column_names.index(name), name, pa.array(arr))
# All input identities, rewards and metadata are unchanged; only targets/discount metadata differ.
old = pq.read_table(CACHE / "inputs/frames.parquet")
changed = ["return_target", "td_reward_return", "td_bootstrap_discount"]
for key in t.column_names:
    if key not in changed:
        assert t[key].equals(old[key]), key
inp = BASE / "inputs"
inp.mkdir()
pq.write_table(t, inp / "frames.parquet", compression="zstd")
m["frames_sha256"] = sha(inp / "frames.parquet")
m["parent_manifest_sha256"] = sha(CACHE / "inputs/manifest.json")
m["value_version"] = "value-v3"
put(inp / "manifest.json", m)
(inp / "_SUCCESS").write_text(sha(inp / "manifest.json"))
(BASE / "causal-overlay").symlink_to(V2 / "causal-overlay", target_is_directory=True)
put(
    BASE / "target-audit.json",
    {
        "status": "PASSED",
        "gamma_per_step": GAMMA,
        "gamma_per_second": GAMMA**30,
        "gamma50": GAMMA**50,
        "effective_horizon_frames": 1 / (1 - GAMMA),
        "effective_horizon_seconds": 1 / (1 - GAMMA) / 30,
        "MC_bootstrap": False,
        "reward_unchanged": True,
        "C": 150,
        "denominator": 9672,
        "successful_terminal_reward_preserved": 0,
        "explicit_sum_sample_frames": 300,
        "max_abs_error": maxerr,
        "targets_sha256": sha(inp / "frames.parquet"),
        "frames": len(t),
        "target_quantiles_normalized": np.quantile(g, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
        "target_quantiles_discounted_cost_frames": np.quantile(g * 9672, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
        "causal_overlay_reused_frames": 537,
        "causal_overlay_sha256": sha(V2 / "causal-overlay/features.npy"),
    },
)
print(json.dumps(read(BASE / "target-audit.json"), indent=2))
