"""Read-only MCAP/JSON audit of recorded prediction_installed blocks at takeover."""

import argparse
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct


def full_block(value):
    """A complete 50 x 58 finite numeric action tensor, including nested payloads."""
    import math

    if isinstance(value, list):
        if len(value) == 50 and all(
            isinstance(r, list) and len(r) == 58 and all(isinstance(x, float | int) and math.isfinite(x) for x in r)
            for r in value
        ):
            return True
        return any(full_block(v) for v in value)
    if isinstance(value, dict):
        return any(full_block(v) for v in value.values())
    return False


def scan(root):
    from mcap.reader import make_reader

    records = []
    types = Counter()
    channels = set()
    errors = []

    def accept(j, fallback):
        if not isinstance(j, dict):
            return
        kind = j.get("event_type", j.get("event", j.get("type", "")))
        types[str(kind)] += 1
        if kind == "prediction_installed":
            stamp = j.get("source_timestamp_ns", j.get("stamp_ns", j.get("timestamp_ns", fallback)))
            if stamp is None:
                errors.append("prediction_without_timestamp")
            else:
                records.append((int(stamp), full_block(j)))
        for value in j.values():
            if isinstance(value, dict):
                accept(value, fallback)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        accept(item, fallback)

    root = Path(root)
    if not root.exists():
        return {"error": "missing archive", "root": str(root)}
    for path in sorted(root.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                accept(json.loads(line), None)
            except (ValueError, TypeError) as e:
                errors.append(str(e))
    mcaps = sorted(root.glob("*.mcap"))
    if not mcaps:
        errors.append("missing_mcap")
    for path in mcaps:
        with path.open("rb") as f:
            reader = make_reader(f)
            summary = reader.get_summary()
            if summary is None:
                raise ValueError("Indexed MCAP summary required")
            topics = []
            for c in summary.channels.values():
                schema = summary.schemas.get(c.schema_id)
                if c.message_encoding == "json" or (
                    schema and schema.name in ("std_msgs/msg/String", "std_msgs/String")
                ):
                    topics.append(c.topic)
                    channels.add(c.topic)
            for _schema, ch, msg in reader.iter_messages(topics=topics, log_time_order=False):
                try:
                    if ch.message_encoding == "json":
                        body = msg.data
                    else:
                        endian = "<" if msg.data[1] & 1 else ">"
                        count = struct.unpack(endian + "I", msg.data[4:8])[0]
                        body = msg.data[8 : 8 + count].rstrip(b"\0")
                    if b"prediction_installed" in body:
                        accept(json.loads(body), msg.log_time)
                except (ValueError, TypeError, UnicodeDecodeError) as e:
                    errors.append(str(e))
    return {
        "root": str(root),
        "records": sorted(set(records)),
        "prediction_event_types": dict(types),
        "json_topics": sorted(channels),
        "errors": errors,
    }


def audit(index, output, workers=2):
    index = json.loads(Path(index).read_text())
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    roots = {uid: e["raw_archive"] for uid, e in index["episodes"].items()}
    archives = sorted({roots[e["episode_uid"]] for e in index["events"]})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(archives, pool.map(scan, archives), strict=True))
    rows = []
    for e in index["events"]:
        result = results[roots[e["episode_uid"]]]
        records = result.get("records", [])
        times = [r[0] for r in records]
        pos = bisect_right(times, e["human_start_ns"]) - 1
        rows.append(
            {
                "event_key": e["event_key"],
                "reason": e["reason"],
                "archive": result["root"],
                "latest_prediction_installed_ns": None if pos < 0 else records[pos][0],
                "complete_block": pos >= 0 and records[pos][1],
                "audit_error": result.get("error") or result.get("errors"),
            }
        )
    counts = {}
    for reason in ("F01_early", "F02_retry", "F03_roll", "F04_other"):
        items = [r for r in rows if r["reason"] == reason]
        counts[reason] = {
            "takeovers": len(items),
            "latest_event_found": sum(r["latest_prediction_installed_ns"] is not None for r in items),
            "complete_action_blocks": sum(r["complete_block"] for r in items),
            "audit_errors": sum(bool(r["audit_error"]) for r in items),
        }
    report = {
        "schema": "recap-prediction-audit-v2",
        "takeovers": len(rows),
        "archives_scanned": len(results),
        "by_reason": counts,
        "rows": rows,
        "archives": list(results.values()),
        "read_only": True,
        "gpu_used": False,
    }
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"takeovers": len(rows), "by_reason": counts}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    audit(a.index, a.output, a.workers)
