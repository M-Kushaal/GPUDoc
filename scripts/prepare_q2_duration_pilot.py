"""Build a matched four/five-sample Q2 extension without changing the old pilot."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from prepare_q2_detection_pilot import LEAK_KEYS, PROMPT, digest_wave, read_candidates, reference, spread
from score_q2_detection import read_rows


def overlaps(a, b):
    return {key: len({r[key] for r in a} & {r[key] for r in b}) for key in LEAK_KEYS}


def pair_at_boundary(row, depth, quartile, scaler, occupied, max_edit):
    name, channel = next(iter(row["channels"].items()))
    raw = channel["raw"]
    baseline = row["reference"]["baseline"]
    cutoff, low = baseline - 20, baseline - depth
    if low < 0:
        return None
    # Retain the real fifth sample when it is already above the cutoff.
    # Requiring clean neighbors confines the intervention to exactly this event.
    options = []
    for start in range(11, len(raw) - 5):
        if start * 4 // len(raw) != quartile:
            continue
        if min(raw[start-1], raw[start+5]) <= cutoff:
            continue
        quiet_fifth = raw[start+4] if raw[start+4] > cutoff else cutoff + 0.1
        cost = sum(abs(v - low) for v in raw[start:start+4]) + max(
            abs(raw[start+4] - low), abs(raw[start+4] - quiet_fifth))
        if cost <= max_edit:
            options.append((cost, start, quiet_fifth))
    for cost, start, quiet_fifth in sorted(options):
        four = raw.copy()
        four[start:start+4] = [low] * 4
        four[start+4] = quiet_fifth
        five = four.copy()
        five[start+4] = low
        refs = [reference(wave, row["cadence_s"]) for wave in (four, five)]
        if refs[0]["label"] != "no dip" or [(e["start"], e["end"]) for e in refs[1]["events"]] != [(start, start+5)]:
            continue
        hashes = [digest_wave(wave) for wave in (four, five)]
        if occupied.intersection(hashes):
            continue
        pair_id = "q2-duration-" + hashlib.sha256(
            f"{row['original_id']}:{start}:{depth}".encode()).hexdigest()[:24]
        scale = scaler[channel["scaler_key"]]
        shared = dict(pair_id=pair_id, onset=start, edit_index=start+4, depth_pp=depth,
                      source_waveform_hash=row["single_waveform_hash"],
                      four_sample_hash=hashes[0], five_sample_hash=hashes[1],
                      source_edit_cost_pp=cost)
        result = []
        for role, length, wave, ref, fingerprint in zip(
                ("original", "edited"), (4, 5), (four, five), refs, hashes):
            # These roles match the existing pair scorer. Both rows are derived
            # from a separate real source, recorded as original_id.
            ch = dict(channel, raw=wave, z=[(v-scale["mean"])/scale["scale"] for v in wave])
            result.append(dict(row, **shared, id=f"{pair_id}-{length}", pair_role=role,
                               drop_samples=length, answer=ref["label"], reference=ref,
                               single_waveform_hash=fingerprint, channels={name: ch},
                               provenance="Matched synthetic duration edit of real Reveal utilization"))
        return result
    return None


def select_pairs(rows, count, rng, scaler, occupied, source_ids, max_edit):
    candidates = list(spread(
        [r for r in rows if r["answer"] == "no dip" and r["original_id"] not in source_ids], rng))
    pairs = []
    used_runs = set()
    skipped = Counter()
    depths = (20, 22, 25, 30)
    for i in range(count):
        # Cycle position and depth independently. Use each recording at most once.
        quartile = i % 4
        depth = depths[(i // 4 + quartile) % len(depths)]
        for index, row in enumerate(candidates):
            if row["run"] in used_runs:
                continue
            pair = pair_at_boundary(row, depth, quartile, scaler, occupied, max_edit)
            if pair is None:
                continue
            used_runs.add(row["run"])
            occupied.update(r["single_waveform_hash"] for r in pair)
            occupied.add(row["single_waveform_hash"])
            pairs.extend(pair)
            candidates.pop(index)
            break
        else:
            skipped[f"no_suitable_source:quartile_{quartile}:depth_{depth}"] += 1
    return pairs, dict(skipped)


def summary(rows):
    one = rows[::2]
    return dict(pairs=len(one), rows=len(rows), labels=dict(Counter(r["answer"] for r in rows)),
                groups=dict(Counter(r["group"] for r in one)), recordings=len({r["run"] for r in one}),
                depth_pp=dict(Counter(r["depth_pp"] for r in one)),
                onset_quartiles=dict(Counter(r["onset"] * 4 // 256 + 1 for r in one)),
                onset_range=[min(r["onset"] for r in one), max(r["onset"] for r in one)] if one else [],
                largest_source_edit_cost_pp=max((r["source_edit_cost_pp"] for r in one), default=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--train-pairs", type=int, default=60)
    parser.add_argument("--heldout-pairs", type=int, default=24)
    parser.add_argument("--max-edit-pp", type=float, default=55,
                        help="maximum sum of absolute sample changes per member (default: 55)")
    args = parser.parse_args()
    if args.output.exists() or min(args.train_pairs, args.heldout_pairs, args.max_edit_pp) <= 0:
        parser.error("expected positive counts and edit budget and a fresh output directory")
    old = args.previous
    scaler_path = args.source / "scaler.json"
    if any(p.read_bytes() != scaler_path.read_bytes() for p in
           (old/"scaler.json", old/"counterfactual/scaler.json")):
        raise ValueError("Previous scaler differs from the prepared training scaler")
    real_train, real_val, original_probe = [list(read_rows(old/p).values()) for p in
        ("train.jsonl", "validation.jsonl", "counterfactual/validation.jsonl")]
    originals = real_train + real_val + original_probe
    if any(r["question"] != PROMPT for r in originals):
        raise ValueError("Original pilot prompt does not match the Q2 builder")
    occupied = {r["single_waveform_hash"] for r in originals}
    original_ids = {r["original_id"] for r in originals}
    scaler = json.loads(scaler_path.read_text())
    assignments = json.loads((args.source/"manifest.json").read_text())["group_splits"]
    rng = random.Random(args.seed)
    train_candidates, train_scan, train_source_hashes = read_candidates(
        args.source/"train.jsonl", "train", scaler, assignments, set(), 256)
    print("Training candidates scanned", dict(train_scan), flush=True)
    train_pairs, train_skips = select_pairs(train_candidates, args.train_pairs, rng,
                                            scaler, occupied | train_source_hashes, original_ids, args.max_edit_pp)
    del train_candidates
    train = real_train + train_pairs
    train_hashes = {r["single_waveform_hash"] for r in train}
    val_candidates, val_scan, val_source_hashes = read_candidates(
        args.source/"validation.jsonl", "validation", scaler, assignments, train_source_hashes | train_hashes, 256)
    print("Validation candidates scanned", dict(val_scan), flush=True)
    heldout_pairs, val_skips = select_pairs(val_candidates, args.heldout_pairs, rng, scaler,
        occupied | train_hashes | train_source_hashes | val_source_hashes, original_ids, args.max_edit_pp)
    if not train_pairs or not heldout_pairs:
        raise ValueError("No training or held-out pairs met the edit constraints")
    evals = dict(real_validation=real_val, original_probe=original_probe, duration_probe=heldout_pairs)
    leakage = {k: overlaps(train, v) for k, v in evals.items()}
    if any(n for v in leakage.values() for n in v.values()):
        raise ValueError(f"Train/evaluation leakage: {leakage}")
    if any(assignments[r["group"]] != "train" for r in train) or any(
            assignments[r["group"]] != "validation" for rows in evals.values() for r in rows):
        raise ValueError("Unexpected group split")
    eval_overlap = {f"{a}/{b}": overlaps(evals[a], evals[b]) for i, a in enumerate(evals) for b in list(evals)[i+1:]}
    counts = dict(seed=args.seed, source=str(args.source.resolve()), previous=str(old.resolve()),
                  max_edit_pp=args.max_edit_pp, requested=dict(train_pairs=args.train_pairs, heldout_pairs=args.heldout_pairs),
                  shortfall=dict(train_pairs=args.train_pairs-len(train_pairs)//2,
                                 heldout_pairs=args.heldout_pairs-len(heldout_pairs)//2),
                  training_rows=len(train), training_labels=dict(Counter(r["answer"] for r in train)),
                  training_recordings=len({r["run"] for r in train}),
                  training_groups=len({r["group"] for r in train}),
                  real_validation_rows=len(real_val), original_probe_pairs=len(original_probe)//2,
                  checkpoint_selection="lowest loss on unchanged real validation",
                  train_pairs=summary(train_pairs), heldout_pairs=summary(heldout_pairs),
                  source_scan=dict(train=dict(train_scan), validation=dict(val_scan)),
                  skipped=dict(train=train_skips, validation=val_skips),
                  train_eval_overlap=leakage, eval_overlap=eval_overlap)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp)/"dataset"
        probe = folder/"duration_probe"
        probe.mkdir(parents=True)
        shutil.copytree(old/"counterfactual", folder/"counterfactual")
        shutil.copyfile(old/"validation.jsonl", folder/"validation.jsonl")
        for target in (folder, probe):
            shutil.copyfile(scaler_path, target/"scaler.json")
        with (folder/"train.jsonl").open("wb") as stream:
            stream.write((old/"train.jsonl").read_bytes())
            for row in train_pairs:
                stream.write((json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n").encode())
        with (probe/"validation.jsonl").open("w") as stream:
            for row in heldout_pairs:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
        (folder/"counts.json").write_text(json.dumps(counts, indent=2, sort_keys=True)+"\n")
        folder.rename(args.output)
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
