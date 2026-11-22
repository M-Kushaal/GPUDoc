"""Create small H100 smoke and overfit datasets from the uploaded audit rows."""
import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    splits = {name: {} for name in ("train", "validation", "test")}
    with (args.data / "audit.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["task"], row["feature_count"])
            candidates = splits[row["split"]]
            if key not in candidates or row["window_length"] > candidates[key]["window_length"]:
                candidates[key] = row
    expected = {(task, size) for task in ("Q1", "Q2", "Q3", "Q4", "Q6") for size in (3, 5, 7)}
    for split, rows in splits.items():
        if set(rows) != expected:
            raise ValueError(f"{split} missing audit combinations: {sorted(expected - rows.keys())}")
    args.output.mkdir()
    for folder in (args.output, args.output / "overfit"):
        folder.mkdir(exist_ok=True)
        shutil.copyfile(args.data / "scaler.json", folder / "scaler.json")
        for split, candidates in splits.items():
            # Same rows on both sides only for the deliberate memorization check.
            chosen = splits["train"] if folder.name == "overfit" and split == "validation" else candidates
            with (folder / f"{split}.jsonl").open("w") as stream:
                for key in sorted(chosen):
                    stream.write(json.dumps(chosen[key], allow_nan=False) + "\n")
        print(f"{folder}: {len(expected)} examples per split")


if __name__ == "__main__":
    main()
