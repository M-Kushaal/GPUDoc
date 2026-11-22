"""Add a small, group-balanced seven-feature slice to a built Reveal dataset."""
import argparse
import csv
import json
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from reveal_prepare import CADENCE, SEED, digest, examples, label, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-group-task", type=int, default=20)
    args = parser.parse_args()
    if args.per_group_task < 1 or args.output.exists():
        parser.error("expected a positive cap and a new output directory")
    staging = args.output.with_name(args.output.name + ".building")
    staging.mkdir()
    manifest = json.loads((args.base / "manifest.json").read_text())
    counts = json.loads((args.base / "counts.json").read_text())
    config = json.loads((args.base / "label_config.json").read_text())
    scaler = json.loads((args.base / "scaler.json").read_text())
    inventory = defaultdict(list)
    with (args.base / "inventory.csv").open() as stream:
        for entry in csv.DictReader(stream):
            if entry["split"] == "train" and int(entry["windows"]):
                inventory[entry["group"]].append(entry)
    # The base build already checks exact duplicate windows across splits. Read
    # the fingerprints of exported holdouts too, in case a new feature set
    # makes an otherwise unused window eligible for addition.
    heldout = set()
    for split in ("validation", "test"):
        with (args.base / f"{split}.jsonl").open("rb") as stream:
            for line in stream:
                key = b'"waveform_hash":"'
                pos = line.find(key)
                if pos < 0:
                    raise ValueError("missing waveform hash")
                heldout.add(line[pos + len(key):pos + len(key) + 64].decode("ascii"))
    rng = random.Random(SEED + 7)
    added, selected_ids = [], set()
    tasks = {"Q1", "Q2", "Q3", "Q4", "Q6"}
    with zipfile.ZipFile(args.archive) as archive:
        for group, members in sorted(inventory.items()):
            rng.shuffle(members)
            totals = Counter()
            for entry in members:
                entry.update(rows=0, mapped_channels=0)
                for stamp, width, channels in windows(archive, archive.getinfo(entry["member"]), entry, Counter()):
                    h = digest(json.dumps({k: c["raw"] for k, c in sorted(channels.items())}, separators=(",", ":")))
                    if h in heldout:
                        continue
                    name = entry["member"]
                    row = dict(source="reveal", source_member=name, run=name, group=group, split="train",
                               start_s=(stamp - datetime(1970, 1, 1, tzinfo=stamp.tzinfo)).total_seconds(),
                               start_timestamp=stamp.isoformat(), window_length=width, cadence_s=CADENCE,
                               channels=channels, waveform_hash=h)
                    for candidate in examples(row, include_train_seven=True, sizes={7}):
                        task = candidate["task"]
                        if totals[task] >= args.per_group_task:
                            continue
                        labeled = label(candidate)
                        reference = labeled["reference"]
                        if task == "Q4" and reference["anchor"] is None:
                            continue
                        if task == "Q6":
                            labeled["question"] = candidate["diagnostic_context"] + " " + labeled["question"]
                        key = digest(f"{name}:{stamp.isoformat()}:{task}:7:{width}")
                        if key in selected_ids:
                            continue
                        for feature, channel in labeled["channels"].items():
                            scale_key = "reveal/" + channel["metric"]
                            scale = scaler[scale_key]
                            labeled["channels"][feature] = dict(
                                channel, scaler_key=scale_key,
                                z=[(v - scale["mean"]) / scale["scale"] for v in channel["raw"]])
                        labeled.update(id=key, provenance=reference["provenance"])
                        added.append(labeled)
                        selected_ids.add(key)
                        totals[task] += 1
                        stat_key = f"examples/train/{task}/7/{width}"
                        counts[stat_key] = counts.get(stat_key, 0) + 1
                    if all(totals[t] == args.per_group_task for t in tasks):
                        break
                if all(totals[t] == args.per_group_task for t in tasks):
                    break
            print(group, dict(totals), flush=True)
    if {r["task"] for r in added} != tasks:
        raise ValueError("seven-feature training slice does not cover all tasks")
    for name in ("validation.jsonl", "test.jsonl", "inventory.csv", "scaler.json", "quality.json"):
        os.link(args.base / name, staging / name)
    for name in ("train.jsonl", "audit.jsonl"):
        shutil.copyfile(args.base / name, staging / name)
    with (staging / "train.jsonl").open("a") as stream:
        for row in added:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    with (staging / "audit.jsonl").open("a") as stream:
        for task in sorted(tasks):
            stream.write(json.dumps(next(r for r in added if r["task"] == task), allow_nan=False) + "\n")
    info = dict(seed=SEED+7, cap_per_group_task=args.per_group_task, count=len(added),
                tasks=dict(Counter(r["task"] for r in added)), base=args.base.name)
    for name, data in (("manifest", dict(manifest, seven_feature_training=info)),
                       ("label_config", dict(config, seven_feature_training=info)),
                       ("counts", dict(counts, seven_feature_training=info))):
        (staging / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    staging.rename(args.output)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
