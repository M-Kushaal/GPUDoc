"""Build a balanced Q2 detection pilot from train and validation only."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
from tempfile import TemporaryDirectory

from reveal_labels import dips

PROMPT = ("Use the median of the first 10 utilization samples as the baseline. "
          "Starting after those 10 samples, is utilization at least 20 percentage "
          "points below baseline for at least five consecutive samples? "
          "Reply with exactly dip or no dip.")
LABELS = ("dip", "no dip")
LEAK_KEYS = ("group", "run", "source_member", "original_id", "id", "single_waveform_hash")


def digest_wave(values):
    return hashlib.sha256(struct.pack(f">{len(values)}d", *(float(v) or 0.0 for v in values))).hexdigest()


def near_miss(values, baseline):
    cutoff = baseline - 20
    if any(v <= cutoff for v in values[10:]):
        return "short_drop"
    if any(cutoff < max(values[i:i+5]) <= cutoff + 2 for i in range(10, len(values)-4)):
        return "within_2pp_for_5_samples"
    return None


def reference(values, cadence):
    result = dips(values, cadence)
    if not result["complete"]:
        raise ValueError("insufficient_coverage")
    outcome = "dip" if result["events"] else "no dip"
    result.update(label=outcome, near_miss=near_miss(values, result["baseline"]) if outcome == "no dip" else None)
    return result


def convert(row, split, scaler, assignments):
    if row.get("split") != split or assignments.get(row.get("group")) != split:
        raise RuntimeError(f"Unexpected workload assignment for {row.get('id')}")
    eligible = [f for f in row["reference"]["rows"] if f.get("eligible")]
    if len(eligible) != 1 or eligible[0].get("metric") != "gpu_util":
        raise ValueError("ambiguous_reference")
    fact = eligible[0]
    name = fact["feature"]
    ch = row["channels"].get(name)
    if not ch or ch.get("metric") != "gpu_util" or ch.get("unit") != "%":
        raise ValueError("missing_utilization_channel")
    raw, z = ch["raw"], ch["z"]
    if len(raw) != row["window_length"] or any(type(v) not in (int, float) or not 0 <= v <= 100 for v in raw):
        raise ValueError("invalid_coverage")
    cadence = row["cadence_s"]
    if not math.isfinite(cadence) or cadence <= 0:
        raise ValueError("invalid_cadence")
    ref = reference(raw, cadence)
    if not fact.get("complete") or any(ref[k] != fact.get(k) for k in ("baseline", "events")):
        raise ValueError("source_reference_mismatch")
    key = ch.get("scaler_key", row["source"] + "/" + name)
    stat = scaler.get(key)
    if not stat or len(z) != len(raw) or not all(math.isclose(b, (a-stat["mean"])/stat["scale"], abs_tol=1e-10)
                                               for a, b in zip(raw, z)):
        raise ValueError("scaler_mismatch")
    out = {k: row[k] for k in ("group", "run", "source_member", "source", "cadence_s",
                              "start_timestamp", "window_length")}
    out.update(id="q2d-" + row["id"], original_id=row["id"], split=split,
               task="Q2", provenance="Reveal raw utilization, deterministic dips rule",
               question=PROMPT, answer=ref["label"], reference=ref,
               single_waveform_hash=digest_wave(raw),
               channels={name: dict(ch, scaler_key=key)})
    return out


def read_candidates(path, split, scaler, assignments, forbidden, window_length):
    rows = []
    stats = Counter()
    fingerprints = set()
    with path.open("rb") as stream:
        for line in stream:
            if b'"task":"Q2"' not in line and b'"task": "Q2"' not in line:
                continue
            row = json.loads(line)
            if row["task"] != "Q2":
                continue
            stats["q2_rows"] += 1
            try:
                item = convert(row, split, scaler, assignments)
            except (KeyError, TypeError, ValueError) as exc:
                stats["excluded:" + str(exc)] += 1
                continue
            h = item["single_waveform_hash"]
            if h in forbidden:
                stats["excluded:waveform_also_in_train_source"] += 1
            elif h in fingerprints:
                stats["excluded:duplicate_waveform"] += 1
            else:
                fingerprints.add(h)
                if window_length is not None and item["window_length"] != window_length:
                    stats["excluded:other_window_length"] += 1
                    continue
                rows.append(item)
                stats["eligible:" + item["answer"]] += 1
                if item["reference"]["near_miss"]:
                    stats["eligible:near_miss"] += 1
    return rows, stats, fingerprints


def spread(rows, rng):
    groups = defaultdict(lambda: defaultdict(deque))
    rng.shuffle(rows)
    for row in rows:
        groups[row["group"]][row["run"]].append(row)
    order = list(groups)
    rng.shuffle(order)
    queues = {}
    for group in order:
        runs = list(groups[group])
        rng.shuffle(runs)
        queues[group] = deque(runs)
    active = deque(order)
    while active:
        group = active.popleft()
        run = queues[group].popleft()
        remaining = groups[group][run]
        yield remaining.popleft()
        if remaining:
            queues[group].append(run)
        if queues[group]:
            active.append(group)


def select(rows, requested, rng):
    positive = [r for r in rows if r["answer"] == "dip"]
    negative = [r for r in rows if r["answer"] == "no dip"]
    n = min(requested // 2, len(positive), len(negative))
    if not n:
        raise ValueError("Cannot build a balanced split")
    bins = defaultdict(list)
    for r in positive:
        event = r["reference"]["events"][0]
        pos = min(3, 4 * event["start"] // r["window_length"])
        size = min(3, (event["end"] - event["start"] - 5) // 5)
        bins[pos, size].append(r)
    queues = deque(iter(spread(bins[key], rng)) for key in sorted(bins))
    chosen = []
    while len(chosen) < n:
        queue = queues.popleft()
        row = next(queue, None)
        if row is not None:
            chosen.append(row)
            queues.append(queue)
    near = [r for r in negative if r["reference"]["near_miss"]]
    hard = list(spread(near, rng))[:n // 2]
    used = {r["id"] for r in hard}
    rest = [r for r in negative if r["id"] not in used]
    chosen += hard + list(spread(rest, rng))[:n - len(hard)]
    rng.shuffle(chosen)
    return chosen


def make_pairs(rows, scaler, count, rng, forbidden):
    pairs = []
    candidates = {label: iter(spread([r for r in rows if r["answer"] == label], rng)) for label in LABELS}
    used = set(forbidden)
    for i in range(count):
        want = LABELS[i % 2]
        for row in candidates[want]:
            name, channel = next(iter(row["channels"].items()))
            raw = channel["raw"]
            edited = raw.copy()
            cutoff = row["reference"]["baseline"] - 20
            if want == "dip":
                for event in row["reference"]["events"]:
                    for index in range(event["start"] + 4, event["end"], 5):
                        edited[index] = cutoff + 0.1
                direction = "remove_dip"
            else:
                if cutoff < 0:
                    continue
                start = min(range(10, len(raw) - 4), key=lambda j: (
                    sum(x > cutoff for x in raw[j:j+5]),
                    sum(max(0, x-cutoff) for x in raw[j:j+5]), j))
                edited[start:start+5] = [min(v, cutoff) for v in raw[start:start+5]]
                direction = "add_dip"
            changed = [j for j, (a, b) in enumerate(zip(raw, edited)) if a != b]
            ref = reference(edited, row["cadence_s"])
            if not changed or edited[:10] != raw[:10] or ref["label"] == want:
                raise RuntimeError("Counterfactual edit did not flip the rule with baseline intact")
            fingerprint = digest_wave(edited)
            if fingerprint in used:
                continue
            used.add(fingerprint)
            pair_id = f"q2-pair-{i+1:03d}"
            common = dict(pair_id=pair_id, edit_direction=direction,
                          edit_interval=[changed[0], changed[-1] + 1], edited_indices=changed)
            stat = scaler[channel["scaler_key"]]
            alternative = dict(channel, raw=edited, z=[(v-stat["mean"])/stat["scale"] for v in edited])
            pairs += [
                dict(row, **common, id=pair_id+"-original", pair_role="original"),
                dict(row, **common, id=pair_id+"-edited", pair_role="edited", answer=ref["label"],
                     provenance="Counterfactual edit of real Reveal utilization, deterministic dips rule",
                     reference=ref, single_waveform_hash=fingerprint, channels={name: alternative}),
            ]
            break
        else:
            break
    return pairs


def describe(rows):
    positives = [r for r in rows if r["answer"] == "dip"]
    position = [r["reference"]["events"][0]["start"] for r in positives]
    duration = [e["end"]-e["start"] for r in positives for e in r["reference"]["events"]]
    return dict(total=len(rows), labels=dict(Counter(r["answer"] for r in rows)),
                near_misses=dict(Counter(r["reference"]["near_miss"] for r in rows if r["reference"]["near_miss"])),
                groups=dict(Counter(r["group"] for r in rows)), recordings=len({r["run"] for r in rows}),
                window_lengths=dict(Counter(r["window_length"] for r in rows)),
                positive_first_event_start_samples=[min(position), max(position)] if position else [],
                positive_duration_samples=[min(duration), max(duration)] if duration else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261121, help="sampling seed (default: 20261121)")
    parser.add_argument("--window-length", type=int, choices=(64, 128, 256), default=256,
                        help="use a fixed width to prevent length shortcuts (default: 256)")
    parser.add_argument("--train-count", type=int, default=240, help="total rows, even (default: 240)")
    parser.add_argument("--validation-count", type=int, default=60, help="total rows, even (default: 60)")
    parser.add_argument("--pairs", type=int, default=12, help="number of validation probe pairs (default: 12)")
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 1 or any(n < 2 or n % 2 for n in (args.train_count, args.validation_count)):
        parser.error("need a new output directory, positive pair count and positive even split sizes")
    rng = random.Random(args.seed)
    assignments = json.loads((args.source/"manifest.json").read_text())["group_splits"]
    scaler = json.loads((args.source/"scaler.json").read_text())
    train_all, train_scan, train_hashes = read_candidates(args.source/"train.jsonl", "train", scaler, assignments, set(), args.window_length)
    print("Training scan:", dict(train_scan), flush=True)
    train = select(train_all, args.train_count, rng)
    del train_all
    val_all, val_scan, val_hashes = read_candidates(args.source/"validation.jsonl", "validation", scaler, assignments, train_hashes, args.window_length)
    print("Validation scan:", dict(val_scan), flush=True)
    val = select(val_all, args.validation_count, rng)
    shared = {key: len({r[key] for r in train} & {r[key] for r in val}) for key in LEAK_KEYS}
    if any(shared.values()):
        raise ValueError(f"Train/validation leakage: {shared}")
    pairs = make_pairs(val, scaler, args.pairs, rng, train_hashes | val_hashes)
    report = dict(seed=args.seed, window_length=args.window_length, sources=[str((args.source/f).resolve()) for f in
                 ("train.jsonl", "validation.jsonl", "scaler.json", "manifest.json")],
                 requested=dict(train=args.train_count, validation=args.validation_count, pairs=args.pairs),
                 train=describe(train), validation=describe(val),
                 shortfall=dict(train=args.train_count-len(train), validation=args.validation_count-len(val),
                                pairs=args.pairs-len(pairs)//2),
                 counterfactual=dict(pairs=len(pairs)//2, directions=dict(Counter(
                     r["edit_direction"] for r in pairs if r["pair_role"] == "edited"))),
                 exclusions=dict(train=dict(train_scan), validation=dict(val_scan)),
                 train_validation_overlap=shared, group_splits=assignments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp)/"dataset"
        probe = stage/"counterfactual"
        probe.mkdir(parents=True)
        for folder in (stage, probe):
            shutil.copyfile(args.source/"scaler.json", folder/"scaler.json")
        for path, rows in ((stage/"train.jsonl", train), (stage/"validation.jsonl", val), (probe/"validation.jsonl", pairs)):
            with path.open("w") as stream:
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
        (stage/"counts.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
        stage.rename(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
