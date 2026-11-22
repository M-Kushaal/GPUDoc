"""Rebuild Reveal prompts and recover Q6 peer inputs from the original archive."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

from reveal_prepare import windows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    args.output.mkdir()
    counts = Counter()
    stats = json.loads((args.source / "scaler.json").read_text())
    with ZipFile(args.archive) as archive:
        @lru_cache(maxsize=2)
        def recording(member):
            host = re.search(r"_(htc-[a-z0-9]+)\.txt$", member)[1]
            return {(stamp.isoformat(), width): channels
                    for stamp, width, channels in windows(
                        archive, archive.getinfo(member), dict(host=host, rows=0), Counter())}

        for split in ("train", "validation", "test"):
            with (args.source / f"{split}.jsonl").open() as source, (args.output / f"{split}.jsonl").open("w") as out:
                for index, line in enumerate(source):
                    if args.limit is not None and index >= args.limit:
                        break
                    row = json.loads(line)
                    if row["task"] == "Q4":
                        row["question"] = re.sub(
                            r" The utilization dip starts at sample \d+ \(zero-based\)\.", "",
                            row["question"])
                        row["question"] = (
                            "Locate the first qualifying utilization dip from the supplied utilization waveform. "
                            + row["question"])
                    if row["task"] == "Q6":
                        raw = recording(row["source_member"])[row["start_timestamp"], row["window_length"]]
                        metrics = {channel["metric"] for channel in row["channels"].values()}
                        for name, channel in raw.items():
                            if channel["metric"] not in metrics:
                                continue
                            key = "reveal/" + channel["metric"]
                            scale = stats[key]
                            row["channels"][name] = dict(channel, scaler_key=key,
                                z=[(v-scale["mean"])/scale["scale"] for v in channel["raw"]])
                        row["question"] = (
                            "Use only the supplied GPU waveforms to recommend one diagnostic follow-up check. "
                            "Compare first-half and second-half medians using inclusive stability thresholds "
                            "of 5 percentage points for utilization, 5 W for power, 2 degrees C for temperature, "
                            "30 MHz for clocks and 256 MiB for memory used. "
                            "Consider thermal limits when temperature rises and SM clock falls; batch delivery "
                            "when utilization and power fall; clock policy when SM clock falls while median "
                            "utilization is at least 80 percent and stable; memory footprint when memory used "
                            "rises; and device skew when aligned GPU utilization changes differ by more than "
                            "5 percentage points. Prefer checks in that order. Explain the supporting readings "
                            "in plain English, or state that evidence is insufficient.")
                    counts[f"{split}/{row['task']}"] += 1
                    print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)
    shutil.copyfile(args.source / "scaler.json", args.output / "scaler.json")
    (args.output / "counts.json").write_text(json.dumps(counts, indent=2))
    (args.output / "manifest.json").write_text(json.dumps(dict(
        source=str(args.source), archive=str(args.archive), limit=args.limit,
        prompt_contract="waveforms and task rules; no computed summaries or dip anchor"), indent=2))

if __name__ == "__main__":
    main()
