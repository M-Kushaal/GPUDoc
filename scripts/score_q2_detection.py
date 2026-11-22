"""Score exact binary Q2 answers; optionally require counterfactual pairs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


LABELS = ("dip", "no dip")


def read_rows(path):
    rows = {}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"{path}:{number}: invalid or duplicate ID {key!r}")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def parse(value):
    if not isinstance(value, str):
        return "invalid"
    value = value.strip().casefold()
    return (value if value in LABELS else "blank" if not value else "invalid")


def score(refs, predictions, pairs=False):
    missing = sorted(refs.keys() - predictions.keys())
    extra = sorted(predictions.keys() - refs.keys())
    if missing or extra:
        raise ValueError(f"ID mismatch: {len(missing)} missing {missing[:5]}, {len(extra)} extra {extra[:5]}")
    counts = {label: Counter({v: 0 for v in (*LABELS, "blank", "invalid")}) for label in LABELS}
    pair_rows = defaultdict(dict)
    for key, ref in refs.items():
        truth = ref["answer"]
        if truth not in LABELS:
            raise ValueError(f"Invalid truth for {key}: {truth!r}")
        observed = parse(predictions[key].get("prediction"))
        counts[truth][observed] += 1
        if pairs:
            pair_id, role = ref.get("pair_id"), ref.get("pair_role")
            if not pair_id or role not in ("original", "edited") or role in pair_rows[pair_id]:
                raise ValueError(f"Malformed pair member {key}")
            pair_rows[pair_id][role] = (truth, observed)
    positives, negatives = (sum(counts[x].values()) for x in LABELS)
    if not positives or not negatives:
        raise ValueError("Both truth classes are needed for balanced accuracy")
    recall = counts["dip"]["dip"] / positives
    specificity = counts["no dip"]["no dip"] / negatives
    report = dict(rows=len(refs), confusion_matrix={k: dict(v) for k,v in counts.items()},
                  dip_recall=recall, no_dip_false_alarm_rate=counts["no dip"]["dip"]/negatives,
                  no_dip_recall=specificity, balanced_accuracy=(recall+specificity)/2,
                  blank=sum(v["blank"] for v in counts.values()),
                  invalid=sum(v["invalid"] for v in counts.values()))
    if pairs:
        both = flips = 0
        for pair_id, roles in pair_rows.items():
            if set(roles) != {"original", "edited"} or roles["original"][0] == roles["edited"][0]:
                raise ValueError(f"Pair {pair_id} needs an original and edited row with opposite labels")
            (a, p), (b, q) = roles["original"], roles["edited"]
            both += int(p == a and q == b)
            flips += int(p in LABELS and q in LABELS and p != q)
        n = len(pair_rows)
        report["counterfactual"] = dict(pairs=n, both_correct=both, both_correct_rate=both/n,
                                        any_valid_flip=flips, any_valid_flip_rate=flips/n,
                                        correct_direction_flip=both, correct_direction_flip_rate=both/n)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--pairs", action="store_true")
    args = parser.parse_args()
    try:
        result = score(read_rows(args.references), read_rows(args.predictions), args.pairs)
    except (KeyError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
