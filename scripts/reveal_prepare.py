"""Stream the full Reveal archive and build a reproducible SFT dataset."""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from statistics import median

from reveal_labels import ACTIONS, CHECKS, FEATURE_SETS, METRICS, NAMES, compare, label, measure

WIDTHS = (256, 128, 64)
CADENCE = 0.1
SEED = 20261120
MEMBER = re.compile(r"Reveal/(?:train|infer)_separated/(?:train|infer|data)_([^/]+)_\d{4}-\d\d-\d\dT[^/]+\.txt$")
MODEL = re.compile(r"^(.+?)for[A-Z]|^((?:Resnet|VGG|ViT)\w+)", re.I)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def group_for(workload):
    match = MODEL.match(workload)
    model = (next(value for value in match.groups() if value) if match
             else workload.split("_", 1)[0])
    return re.sub(r"[^a-z]", "", model.lower())


def number(value):
    try:
        value = float(value)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def windows(z, info, inventory, quality):
    patterns = {field: metric for metric, (field, *_) in METRICS.items()}
    with z.open(info) as stream:
        reader = csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t")
        header = next(reader, [])
        if not header or header[0] != "Unnamed: 0":
            inventory["excluded"] = "unrecognized_header"
            return
        columns = {}
        for index, value in enumerate(header):
            match = re.fullmatch(r"GPU: (.+)\.(\d+)\.([^\[]+)\[([^\]]+)\]", value)
            if not match:
                continue
            field, gpu, host, unit = match.groups()
            metric = patterns.get(field)
            if metric and host == inventory["host"] and unit == METRICS[metric][1].replace("degC", "C"):
                columns[f"gpu{gpu}_{metric}"] = (index, metric)
        inventory["mapped_channels"] = len(columns)
        if not columns:
            inventory["excluded"] = "no_mapped_gpu_columns"
            return

        block = []
        previous = None
        had_full_window = False

        def emit(width):
            selected = block[:width]
            channels = {}
            for name, (index, metric) in columns.items():
                readings = [number(row[index]) for _, row in selected]
                if None not in readings:
                    channels[name] = {"metric": metric, "unit": METRICS[metric][1], "raw": readings}
                else:
                    quality["incomplete_channels"] += 1
            return selected[0][0], width, channels

        def fallback():
            for width in WIDTHS[1:]:
                if len(block) >= width:
                    yield emit(width)
                    return

        for row in reader:
            inventory["rows"] += 1
            try:
                timestamp = datetime.fromisoformat(row[0])
                if len(row) != len(header):
                    raise ValueError("row width")
            except (IndexError, ValueError):
                quality["malformed_rows"] += 1
                if not had_full_window:
                    yield from fallback()
                block.clear()
                previous = None
                had_full_window = False
                continue
            if previous is not None and not 0.09 <= (timestamp - previous).total_seconds() <= 0.11:
                quality["cadence_breaks"] += 1
                if not had_full_window:
                    yield from fallback()
                block.clear()
                had_full_window = False
                if timestamp <= previous:
                    previous = None
                    continue
            previous = timestamp
            block.append((timestamp, row))
            if len(block) == WIDTHS[0]:
                yield emit(WIDTHS[0])
                block.clear()
                had_full_window = True
        if not had_full_window:
            yield from fallback()


def q6_fields(row, device, metrics, peer_pair):
    facts = {}
    for metric in metrics:
        key = f"{device}_{metric}"
        facts[metric] = measure(row["channels"][key]["raw"], metric)
    status = lambda metric: facts.get(metric, {}).get("status")
    findings = {}
    if status("gpu_temp") == "up" and status("gpu_clock") == "down":
        findings[CHECKS[0]] = [f"{device}_gpu_temp:up", f"{device}_gpu_clock:down"]
    if status("gpu_util") == status("gpu_power") == "down":
        findings[CHECKS[1]] = [f"{device}_gpu_util:down", f"{device}_gpu_power:down"]
    high = median(row["channels"][f"{device}_gpu_util"]["raw"]) >= 80
    if status("gpu_clock") == "down" and high and status("gpu_util") == "stable":
        findings[CHECKS[2]] = [f"{device}_gpu_clock:down", f"{device} utilization stayed high"]
    if status("gpu_mem_used") == "up":
        findings[CHECKS[3]] = [f"{device}_gpu_mem_used:up"]
    summary = [
        f"{device} {NAMES[metric]} {fact['status']} ({fact['delta']:+.1f} {fact['unit']})"
        for metric, fact in facts.items()
    ]
    summary.append(f"{device} median utilization: {median(row['channels'][f'{device}_gpu_util']['raw']):.1f}%")
    if peer_pair:
        a, b = peer_pair
        changes = [measure(row["channels"][f"{gpu}_gpu_util"]["raw"], "gpu_util")["delta"] for gpu in (a, b)]
        summary.append(f"Aligned utilization changes: {a} {changes[0]:+.1f} pp, {b} {changes[1]:+.1f} pp")
        if abs(changes[0] - changes[1]) > 5:
            findings[CHECKS[4]] = [f"{a} and {b} utilization changes differed by {abs(changes[0]-changes[1]):.1f} percentage points"]
    catalog = " ".join(f"{check} — {ACTIONS[check]}." for check in CHECKS)
    return dict(findings=findings, coverage_complete=len(metrics) >= 5 and bool(peer_pair),
                diagnostic_context="Verified measurements: " + "; ".join(summary) + ". Candidate checks: " + catalog)


def examples(row, include_train_seven=False, sizes=None):
    channels = row["channels"]
    devices = sorted({key.split("_", 1)[0] for key in channels})
    active = [d for d in devices if sum(v > 0 for v in channels.get(f"{d}_gpu_util", {}).get("raw", []))
              >= row["window_length"] // 4]
    for size, metrics in FEATURE_SETS.items():
        if sizes is not None and size not in sizes:
            continue
        if size == 7 and row["split"] == "train" and not include_train_seven:
            continue
        eligible = [d for d in devices if all(f"{d}_{m}" in channels for m in metrics)]
        eligible_active = [d for d in eligible if d in active]
        device = next(iter(eligible_active or eligible), None)
        if device is None:
            continue
        feature_ids = [f"{device}_{m}" for m in metrics]
        single = dict(row, feature_ids=feature_ids, feature_count=size,
                      channels={key: channels[key] for key in feature_ids})
        for task in ("Q1", "Q2", "Q4", "Q6"):
            candidate = dict(single, task=task)
            if task == "Q4":
                candidate["anchor_feature"] = f"{device}_gpu_util"
            if task == "Q6":
                candidate.update(q6_fields(row, device, metrics, eligible_active[:2] if len(eligible_active) >= 2 else []))
            yield candidate
        if len(eligible_active) >= 2:
            peers = {d: {m: f"{d}_{m}" for m in metrics} for d in eligible_active[:2]}
            selected = [peers[d][m] for m in metrics for d in peers]
            yield dict(row, task="Q3", metrics=metrics, peers=peers, feature_count=size,
                       channels={key: channels[key] for key in selected})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-stratum", type=int, default=None,
                        help="reservoir cap per split, task, feature count, window length and outcome")
    args = parser.parse_args()
    if args.per_stratum is not None and args.per_stratum < 1:
        parser.error("--per-stratum must be positive")
    args.output.mkdir()
    versions = dict(widths=WIDTHS, cadence_s=CADENCE, seed=SEED, metrics=METRICS,
                    feature_sets=FEATURE_SETS, cap=args.per_stratum)
    (args.output / "label_config.json").write_text(json.dumps(versions, indent=2) + "\n")
    with args.metadata.open() as stream:
        metadata = {"Reveal/" + r["source_file"].removeprefix("./"): r for r in csv.DictReader(stream)}
    quality, counts, seen = Counter(), Counter(), Counter()
    reservoirs = defaultdict(list)
    stats = defaultdict(lambda: [0, 0.0, 0.0])
    inventory = []
    randomizer = random.Random(SEED)
    with zipfile.ZipFile(args.archive) as z:
        members = [info for info in z.infolist() if info.filename.startswith("Reveal/") and info.filename.endswith(".txt")]
        groups = {}
        for info in members:
            match = MEMBER.fullmatch(info.filename)
            if match:
                groups[info.filename] = group_for(match[1])
        families = sorted(set(groups.values()), key=lambda name: digest(f"{SEED}:{name}"))
        holdout = max(1, round(len(families) * 0.15))
        if len(families) < 3:
            raise ValueError("Need at least three independent model groups")
        splits = {g: ("test" if i < holdout else "validation" if i < 2 * holdout else "train")
                  for i, g in enumerate(families)}
        waveform_groups = {}
        for i, info in enumerate(members, 1):
            name = info.filename
            group = groups.get(name)
            split = splits.get(group)
            host_match = re.search(r"_(htc-[a-z0-9]+)\.txt$", name)
            entry = dict(member=name, group=group, split=split, host=host_match[1] if host_match else None,
                         rows=0, mapped_channels=0, windows=0, excluded="", metadata=metadata.get(name))
            inventory.append(entry)
            if not group or not entry["host"]:
                entry["excluded"] = "unverifiable_filename"
                continue
            for stamp, width, channels in windows(z, info, entry, quality):
                entry["windows"] += 1
                counts[f"windows/{split}/{width}"] += 1
                if not channels:
                    continue
                fingerprint = digest(json.dumps({k: c["raw"] for k, c in sorted(channels.items())},
                                               separators=(",", ":")))
                previous_split = waveform_groups.setdefault(fingerprint, split)
                if previous_split != split:
                    quality["duplicate_windows_across_splits_excluded"] += 1
                    continue
                if split == "train":
                    for channel in channels.values():
                        count, total, squares = stats[channel["metric"]]
                        raw = channel["raw"]
                        stats[channel["metric"]] = [count + len(raw), total + sum(raw), squares + sum(v*v for v in raw)]
                row = dict(source="reveal", source_member=name, run=name, group=group, split=split,
                           start_s=stamp.timestamp() if stamp.tzinfo else (stamp - datetime(1970, 1, 1)).total_seconds(),
                           start_timestamp=stamp.isoformat(), window_length=width, cadence_s=CADENCE,
                           channels=channels, waveform_hash=fingerprint)
                for candidate in examples(row):
                    result = label(candidate)
                    ref = result["reference"]
                    task = candidate["task"]
                    if task == "Q4" and ref["anchor"] is None:
                        continue
                    if task == "Q6":
                        result["question"] = candidate["diagnostic_context"] + " " + result["question"]
                        outcome = ref["preferred"] or "abstain"
                    elif task == "Q2":
                        outcome = "dip" if any(f.get("events") for f in ref["rows"]) else "quiet"
                    else:
                        outcome = ",".join(sorted({f["status"] for f in ref["rows"]}))
                    stratum = (split, task, candidate["feature_count"], width, outcome)
                    seen[stratum] += 1
                    pool = reservoirs[stratum]
                    limit = args.per_stratum
                    slot = len(pool) if limit is None or len(pool) < limit else randomizer.randrange(seen[stratum])
                    if limit is not None and slot >= limit:
                        continue
                    result["id"] = digest(f"{name}:{stamp.isoformat()}:{task}:{candidate['feature_count']}:{width}")
                    result["provenance"] = ref["provenance"]
                    if slot == len(pool):
                        pool.append(result)
                    else:
                        pool[slot] = result
            if not entry["windows"] and not entry["excluded"]:
                entry["excluded"] = "no_eligible_contiguous_window"
            if i % 100 == 0:
                print(f"Scanned {i}/{len(members)} recordings; {sum(seen.values()):,} label candidates", flush=True)
    scaler = {f"reveal/{metric}": {"mean": total/n, "scale": math.sqrt(max(0, sq/n - (total/n)**2)) or 1,
                                   "samples": n} for metric, (n, total, sq) in stats.items()}
    ids = set()
    with ExitStack() as stack:
        files = {split: stack.enter_context((args.output / f"{split}.jsonl").open("w"))
                 for split in ("train", "validation", "test")}
        audit = stack.enter_context((args.output / "audit.jsonl").open("w"))
        for (split, task, size, width, outcome), pool in sorted(reservoirs.items()):
            for result in sorted(pool, key=lambda row: row["id"]):
                if result["id"] in ids:
                    quality["duplicate_ids_excluded"] += 1
                    continue
                for channel in result["channels"].values():
                    key = "reveal/" + channel["metric"]
                    if key not in scaler:
                        break
                    channel["scaler_key"] = key
                    scale = scaler[key]
                    channel["z"] = [(v - scale["mean"]) / scale["scale"] for v in channel["raw"]]
                else:
                    ids.add(result["id"])
                    files[split].write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
                    counts[f"examples/{split}/{task}/{size}/{width}"] += 1
                    if counts[f"examples/{split}/{task}/{size}/{width}"] == 1:
                        audit.write(json.dumps(result, allow_nan=False) + "\n")
                    continue
                quality["no_training_scaler"] += 1
    with (args.output / "inventory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=inventory[0].keys())
        writer.writeheader()
        writer.writerows(inventory)
    exclusions = Counter(e["excluded"] for e in inventory if e["excluded"])
    manifest = dict(archive=args.archive.name, group_splits=splits, members=len(inventory),
                    metadata_matches=sum(e["metadata"] is not None for e in inventory),
                    source_checksums=(args.archive.parent / "SHA256SUMS").read_text().splitlines(),
                    peer_policy="Same host and timestamps, each device nonzero utilization in at least a quarter of the window; allocation unverified")
    for key, data in (("manifest", manifest), ("scaler", scaler),
                      ("quality", dict(quality, exclusions=exclusions)),
                      ("counts", dict(counts, candidates={"/".join(map(str, k)): v for k, v in sorted(seen.items())}))):
        (args.output / f"{key}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"Saved {len(ids):,} labeled examples from {len(inventory):,} recordings", flush=True)


if __name__ == "__main__":
    main()
