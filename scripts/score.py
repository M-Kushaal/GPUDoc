"""Compare paired held-out trend predictions and retain reviewed answers for human scoring."""
import argparse
import collections
import json
from pathlib import Path


def read(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            row.pop("channels", None)  # Scoring needs targets, not waveform arrays.
            if row["id"] in rows:
                raise ValueError(f"Duplicate ID in {path}")
            rows[row["id"]] = row
    return rows


def score(reference, predictions):
    if not reference or reference.keys() != predictions.keys():
        raise ValueError("Missing/extra prediction IDs. Use full inference for this split.")
    hits, counts = collections.Counter(), collections.Counter()
    review = []
    event_counts = collections.Counter()
    overlaps = []
    groups = set()
    for key, row in reference.items():
        pred = predictions[key]
        if pred["answer"] != row["answer"] or pred["question"] != row["question"]:
            raise ValueError(f"Reference mismatch for {key}")
        groups.add(row["group"])
        if row["task"] == "trend":
            label = pred["prediction"].strip().lower().rstrip(".")
            counts[row["answer"]] += 1
            hits[row["answer"]] += int(label == row["answer"])
        elif row["task"] == "event":
            label = pred["prediction"].strip().lower().rstrip(".")
            event_counts[(row["answer"], label if label in ("yes", "no") else "invalid")] += 1
        elif row["task"] == "interval":
            a, b = map(int, row["answer"].split())
            try:
                c, d = map(int, pred["prediction"].split())
                if not 0 <= c < d <= row["width"]:
                    raise ValueError("outside window")
                overlap = max(0, min(b, d) - max(a, c))
                overlaps.append(overlap / ((b-a) + (d-c) - overlap))
            except ValueError:
                overlaps.append(0.)
        else:
            review.append(pred)
    return dict(examples=len(reference), independent_groups=len(groups), trend_counts=dict(counts),
                trend_exact_accuracy=sum(hits.values()) / sum(counts.values()) if counts else None,
                recall_by_direction={k: hits[k]/v for k,v in counts.items()},
                event_confusion={f"{k[0]} -> {k[1]}": v for k,v in event_counts.items()},
                localized_positive_windows=len(overlaps),
                mean_interval_iou=sum(overlaps)/len(overlaps) if overlaps else None, expert_review=review)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("predictions", type=Path, nargs="+")
    args = p.parse_args()
    refs = read(args.reference)
    for path in args.predictions:
        print(path, json.dumps(score(refs, read(path)), indent=2))
