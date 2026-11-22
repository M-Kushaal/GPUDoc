"""Answer Reveal Q1–Q4 and Q6 JSONL inputs from raw waveforms on CPU."""

import argparse
import json
import math
from pathlib import Path

from reveal_labels import label
from reveal_prepare import q6_fields


def answer_q2(row):
    """Compute Q2 facts from waveforms and render the existing operator text."""
    channels = {
        name: channel
        for name, channel in row["channels"].items()
        if channel["metric"] == "gpu_util"
    }
    if not channels:
        raise ValueError("Q2 requires a GPU utilization channel")
    return answer_window(row, "Q2", channels, list(channels))


def answer_q1(row):
    """Compare half-window medians for the requested features."""
    channels = row["channels"]
    feature_ids = row.get("feature_ids", list(channels))
    if not feature_ids:
        raise ValueError("Q1 requires at least one requested feature")
    return answer_window(row, "Q1", channels, feature_ids)


def answer_q3(row):
    """Compare half-window changes for the specified GPU peers."""
    return answer_window(row, "Q3", row["channels"], (),
                         metrics=row["metrics"], peers=row["peers"])


def answer_q4(row):
    """Report sustained changes ahead of the anchor GPU's first dip."""
    return answer_window(row, "Q4", row["channels"], row["feature_ids"],
                         anchor_feature=row["anchor_feature"])


def answer_q6(row):
    """Evaluate diagnostic rules on the supplied aligned waveforms."""
    width = row["window_length"]
    channels = {
        name: channel
        for name, channel in row["channels"].items()
        if len(channel["raw"]) == width and all(
            type(value) in (int, float) and math.isfinite(value)
            for value in channel["raw"]
        )
    }
    selected = row["feature_ids"]
    device = selected[0].split("_", 1)[0] if selected else ""
    metrics = [channels[name]["metric"] for name in selected
               if name in channels and name.startswith(f"{device}_")]
    peer_pair = []
    inputs = {"task": "Q6", "cadence_s": row["cadence_s"], "channels": channels}
    fields = {"findings": {}, "coverage_complete": False}
    if "gpu_util" in metrics:
        devices = sorted({name.split("_", 1)[0] for name in channels})
        active = [
            peer for peer in devices
            if all(f"{peer}_{metric}" in channels for metric in metrics)
            and sum(value > 0 for value in channels[f"{peer}_gpu_util"]["raw"]) >= width // 4
        ]
        if len(metrics) == len(selected) and len(active) >= 2:
            peer_pair = active[:2]
        fields = q6_fields(inputs, device, metrics, peer_pair)
    result = label(dict(inputs, **fields))
    reference = result["reference"]
    return {
        "id": row["id"],
        "prediction": result["answer"],
        "recommendation": reference["preferred"],
        "alternatives": reference["alternatives"],
        "evidence": reference["evidence"],
        "coverage_complete": reference["coverage_complete"] and len(metrics) == len(selected),
        "peer_pair": peer_pair,
    }


def answer_window(row, task, channels, feature_ids, **task_fields):
    result = label({
        "task": task,
        "channels": channels,
        "feature_ids": feature_ids,
        "feature_metrics": row.get("feature_metrics", {}),
        "cadence_s": row["cadence_s"],
        "window_length": row["window_length"],
        **task_fields,
    })
    reference = result["reference"]
    output = {
        "id": row["id"],
        "prediction": result["answer"],
        "measurements": reference["rows"],
    }
    if task == "Q4":
        output["anchor"] = reference["anchor"]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    handlers = {"Q1": answer_q1, "Q2": answer_q2, "Q3": answer_q3,
                "Q4": answer_q4, "Q6": answer_q6}
    parser.add_argument("--task", choices=handlers, default="Q2")
    args = parser.parse_args()
    answer = handlers[args.task]
    with args.input.open() as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    print(json.dumps(answer(json.loads(line)), allow_nan=False))
                except (KeyError, TypeError, ValueError) as exc:
                    parser.exit(2, f"{args.input}:{number}: {exc}\n")


if __name__ == "__main__":
    main()
