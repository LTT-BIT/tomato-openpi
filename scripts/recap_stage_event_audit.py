"""Bounded read-only sampling of recorded effective policy events and prompts."""

import argparse
import json
from pathlib import Path


def audit(archive, mapping, output):
    from mcap.reader import make_reader

    root = Path(archive)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    expected = json.loads(Path(mapping).read_text())["dagger_stage_prompt_map"]
    rows = []
    seen = set()
    null_requests = 0
    for path in sorted(root.glob("*.mcap")):
        with path.open("rb") as f:
            for _, _channel, message in make_reader(f).iter_messages(
                topics=["/recording/events"], log_time_order=False
            ):
                if b"policy_applied" not in message.data and b"policy_requested" not in message.data:
                    continue
                event = json.loads(message.data[8:].rstrip(b"\0"))
                kind = event.get("event_type", event.get("event"))
                stage, prompt = event.get("stage"), event.get("prompt")
                if stage is None and prompt is None:
                    null_requests += 1
                    continue
                if stage not in expected:
                    raise ValueError("Unknown effective recorded stage: " + str(stage))
                key = (kind, stage)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "archive": str(root),
                        "event": kind,
                        "stage": stage,
                        "prompt": prompt,
                        "source_timestamp_ns": event.get("source_timestamp_ns"),
                        "matches_mapping": prompt == expected[stage],
                    }
                )
                if all(("policy_applied", s) in seen for s in expected):
                    break
    report = {
        "scope": "bounded event sample; not complete historical RPC payload audit",
        "rows": rows,
        "sampled_null_stage_requests": null_requests,
        "all_nonnull_samples_match": bool(rows) and all(r["matches_mapping"] for r in rows),
        "read_only": True,
    }
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    audit(a.archive, a.mapping, a.output)
