"""Prepare bounded, complete recordings on CPU. Paths are relative to the manifest."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

SPLITS = ("train", "validation", "test")
UNITS = {"gpu_util": "%", "gpu_power": "W", "gpu_temp": "degC", "gpu_clock": "MHz",
         "step_time": "ms", "throughput": "samples/s", "node_power": "W", "cpu_util": "%"}
# Minimum change between half-window medians in physical units.
DEADBAND = {"gpu_util": 5, "gpu_power": 5, "gpu_temp": 2, "gpu_clock": 30,
            "step_time": 1, "throughput": 1, "node_power": 5, "cpu_util": 5}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def fixture(out):
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(17)
    runs = []
    for i in range(18):
        t = np.arange(128)
        change = [-30, 0, 30][i % 3] * (t % 64 >= 32)
        util = 55 + rng.normal(0, 1, len(t)) + change
        name = f"run-{i}.csv"
        pd.DataFrame({"seconds": t, "busy_fraction": util / 100,
                      "board_W": 70 + 2 * util}).to_csv(out / name, index=False)
        runs.append(dict(id=f"fixture-{i}", group=f"trial-{i}", file=name, source="fixture",
                         split="train" if i < 12 else "validation" if i < 15 else "test"))
    schema = dict(time="seconds", time_unit="s", cadence_s=1, features={
        "gpu_util": {"column": "busy_fraction", "factor": 100},
        "gpu_power": {"column": "board_W"}})
    write_json(out / "manifest.json", {"schemas": {"fixture": schema}, "runs": runs})


def inspect_file(path, sep=",", header="infer"):
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        print(pq.ParquetFile(path).schema_arrow)
    else:
        frame = pd.read_csv(path, sep=sep, header=header, nrows=3)
        print(frame.dtypes.to_string())


def read_run(root, run, schema):
    path = root / run["file"]
    if run["source"].lower().startswith("alibaba"):
        raise ValueError("Use alibaba_context.py for instance-lifetime aggregates.")
    mapping = schema["features"]
    if not mapping or set(mapping) - UNITS.keys():
        raise ValueError(f"Unknown or empty feature mapping: {list(mapping)}")
    where = run.get("where", {})
    long = schema.get("long")
    fields = [long["metric"], long["value"]] if long else [v["column"] for v in mapping.values()]
    columns = list(dict.fromkeys([schema["time"], *where, *fields]))
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        available = pq.ParquetFile(path).schema_arrow.names
        frame = pd.read_parquet(path, columns=[c for c in columns if c in available])
        if schema["time"] not in frame:
            frame = frame.reset_index()
        frame = frame[columns]
    else:
        frame = pd.read_csv(path, sep=schema.get("sep", ","), usecols=columns)
    for key, value in where.items():
        frame = frame.loc[frame[key].astype(str) == str(value)]
    if long:
        names = [v["column"] for v in mapping.values()]
        selected = frame[frame[long["metric"]].isin(names)]
        frame = selected.pivot(index=schema["time"], columns=long["metric"], values=long["value"]).reset_index()
        for name in names:
            if name not in frame:
                frame[name] = np.nan
    times = frame[schema["time"]]
    unit = schema["time_unit"]
    if unit == "datetime":
        if times.isna().any():
            raise ValueError("Missing timestamp")
        seconds = pd.to_datetime(times, utc=True)
        seconds = (seconds - seconds.min()).dt.total_seconds().to_numpy()
    else:
        seconds = pd.to_numeric(times).to_numpy(dtype=float) * {"s": 1, "ms": .001, "us": 1e-6, "ns": 1e-9}[unit]
    if len(seconds) == 0 or not np.isfinite(seconds).all() or len(set(seconds)) != len(seconds):
        raise ValueError(f"{run['id']}: empty, invalid or duplicated time; filter one device per recording")
    order = np.argsort(seconds)
    seconds = seconds[order]
    data = {}
    for key, spec in mapping.items():
        values = pd.to_numeric(frame[spec["column"]], errors="coerce").to_numpy(dtype=float)[order]
        data[key] = values * spec.get("factor", 1) + spec.get("offset", 0)
    return seconds - seconds[0], data


def validate(manifest, root):
    groups, ids, files = {}, set(), set()
    for r in manifest["runs"]:
        identity = ((root / r["file"]).resolve(), json.dumps(r.get("where", {}), sort_keys=True))
        if identity in files or r["id"] in ids or r["split"] not in SPLITS:
            raise ValueError(f"Duplicate input/id or unknown split: {r}")
        files.add(identity)
        ids.add(r["id"])
        if groups.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError(f"Group crosses partitions: {r['group']}")
    if set(groups.values()) != set(SPLITS):
        raise ValueError("Supply independent groups for train, validation and test.")


def trend(values, band):
    half = len(values) // 2
    delta = float(np.median(values[half:]) - np.median(values[:half]))
    return ("up" if delta > band else "down" if delta < -band else "stable"), delta


def event_task(run, start, width):
    """Only supervise windows entirely covered by an independent annotation review."""
    labels = run.get("event_labels")
    if labels is None:
        return []
    def ranges(name):
        result = labels[name]
        if any(len(pair) != 2 or not all(type(i) is int for i in pair)
               or not 0 <= pair[0] < pair[1] for pair in result):
            raise ValueError(f"Invalid half-open step ranges in {run['id']}/{name}")
        return result
    coverage = ranges("reviewed")
    intervals = ranges("positive")
    if not labels.get("provenance"):
        raise ValueError("Event labels require provenance")
    if any(not any(c <= a and b <= d for c, d in coverage) for a, b in intervals):
        raise ValueError("An event falls outside reviewed coverage")
    end = start + width
    if not any(c <= start and end <= d for c, d in coverage):
        return []
    hits = [(max(a, start)-start, min(b, end)-start) for a,b in intervals if a < end and b > start]
    # One binary target per window; localization uses a single contiguous reference interval.
    tasks = [dict(task="event", question="Does this window contain an annotated anomaly? Answer yes or no.",
                  answer="yes" if hits else "no", provenance=labels["provenance"])]
    if len(hits) == 1:
        a, b = hits[0]
        tasks.append(dict(task="interval", question="Give the anomaly interval as two zero-based sample offsets: start end (end exclusive).",
                          answer=f"{a} {b}", provenance=labels["provenance"], width=width))
    return tasks


def prepare(manifest_path, out, width):
    if width < 4 or width % 2 or out.exists():
        raise ValueError("Use an even window >=4 and a new output path.")
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    validate(manifest, root)
    # Merge per-record means and sums of squared deviations (parallel Welford).
    moments = {}
    for run in manifest["runs"]:
        if run["split"] != "train":
            continue
        _, series = read_run(root, run, manifest["schemas"][run["source"]])
        for feature, data in series.items():
            v = data[np.isfinite(data)]
            if not len(v):
                continue
            key = run["source"] + "/" + feature
            n, m, ss = moments.get(key, (0, 0., 0.))
            total = n + len(v)
            diff = v.mean() - m
            moments[key] = (total, m + diff * len(v) / total,
                            ss + ((v - v.mean()) ** 2).sum() + diff ** 2 * n * len(v) / total)
    stats = {k: dict(count=int(n), mean=float(m), scale=math.sqrt(ss / n) or 1.)
             for k, (n, m, ss) in moments.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        write_json(stage / "scaler.json", stats)
        write_json(stage / "manifest.json", manifest)
        counts = {split: 0 for split in SPLITS}
        audit = []
        reviewed = {}
        for annotation in manifest.get("annotations", []):
            key = (annotation["run"], annotation["start_step"])
            if not all(isinstance(annotation.get(k), str) and annotation[k].strip()
                       for k in ("question", "answer", "provenance")):
                raise ValueError("Each reviewed QA requires question, answer and provenance")
            reviewed.setdefault(key, []).append(annotation)
        for run in manifest["runs"]:
            schema = manifest["schemas"][run["source"]]
            t, data = read_run(root, run, schema)
            cadence = float(schema["cadence_s"])
            if not math.isfinite(cadence) or cadence <= 0:
                raise ValueError("Expected positive cadence in seconds")
            path = stage / (run["split"] + ".jsonl")
            quality = dict(run=run["id"], split=run["split"], rows=len(t), tail_steps=len(t) % width,
                           windows_written=0, windows_with_gaps=0, windows_without_channels=0,
                           excluded_channel_windows={})
            audit.append(quality)
            with path.open("a", encoding="utf-8") as f:
                for start in range(0, len(t) - width + 1, width):
                    sl = slice(start, start + width)
                    if not np.allclose(np.diff(t[sl]), cadence, rtol=.1, atol=1e-7):
                        quality["windows_with_gaps"] += 1
                        continue
                    channels, tasks = {}, []
                    for name, raw in data.items():
                        v = raw[sl]
                        stat = stats.get(run["source"] + "/" + name)
                        if stat is None or not np.isfinite(v).all():
                            excluded = quality["excluded_channel_windows"]
                            excluded[name] = excluded.get(name, 0) + 1
                            continue
                        answer, delta = trend(v, DEADBAND[name])
                        channels[name] = {"unit": UNITS[name], "raw": v.tolist(),
                                          "z": ((v - stat["mean"]) / stat["scale"]).tolist()}
                        q = (f"Compare the second half median of {name} with the first half. "
                             f"Changes within {DEADBAND[name]} {UNITS[name]} count as stable. "
                             "Answer with one word: up, down, or stable.")
                        tasks.append(dict(question=q, answer=answer, task="trend", feature=name,
                                          delta=delta, provenance="measured"))
                    if not channels:
                        quality["windows_without_channels"] += 1
                        continue
                    quality["windows_written"] += 1
                    tasks.extend(event_task(run, start, width))
                    for a in reviewed.pop((run["id"], start), []):
                        tasks.append(dict(question=a["question"], answer=a["answer"],
                                          task="reviewed", provenance=a["provenance"]))
                    for i, task in enumerate(tasks):
                        row = dict(id=f"{run['id']}/{start}/{i}", run=run["id"], group=run["group"],
                                   source=run["source"], start_s=float(t[start]), cadence_s=cadence,
                                   channels=channels, **task)
                        f.write(json.dumps(row, allow_nan=False) + "\n")
                        counts[run["split"]] += 1
        if reviewed or not all(counts.values()):
            raise ValueError(f"Unmatched annotations {list(reviewed)} or empty split {counts}; inspect cadence and width.")
        write_json(stage / "counts.json", counts)
        write_json(stage / "quality.json", audit)
        stage.rename(out)
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fixture").add_argument("directory", type=Path)
    check = sub.add_parser("inspect")
    check.add_argument("file", type=Path)
    check.add_argument("--sep", default=",")
    prep = sub.add_parser("prepare")
    prep.add_argument("manifest", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--width", type=int, default=64)
    args = p.parse_args()
    if args.cmd == "fixture":
        fixture(args.directory)
    elif args.cmd == "inspect":
        inspect_file(args.file, args.sep)
    else:
        prepare(args.manifest, args.out, args.width)
