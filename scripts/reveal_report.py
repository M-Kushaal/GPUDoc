"""Report Q1–Q4 and Q6 for aligned windows in a Reveal archive recording."""

import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from answer_q2 import answer_q1, answer_q2, answer_q3, answer_q4, answer_q6
from reveal_labels import ACTIONS, describe_evidence
from reveal_prepare import CADENCE, FEATURE_SETS, examples, windows


HEADINGS = {
    "Q1": "What changed",
    "Q2": "Utilization dips",
    "Q3": "GPU comparison",
    "Q4": "Changes before the dip",
    "Q6": "Suggested check",
}

Q6_FOLLOW_UP = {
    "CHECK_THERMAL_LIMITS": "Look for throttle indicators during that interval to see whether a thermal limit was active.",
    "CHECK_BATCH_DELIVERY": "Compare input-queue depth and step timings in the same interval to see whether batch delivery stalled.",
    "CHECK_CLOCK_POLICY": "Compare requested clocks with the power cap and recorded throttle reasons during the slowdown in clocks.",
    "CHECK_MEMORY_FOOTPRINT": "Check allocation history in the same window for a growing allocation and verify whether memory pressure rose.",
    "CHECK_DEVICE_SKEW": "Compare work assigned to each GPU and check whether either device spent longer waiting at synchronization points.",
}


def q6_report_text(answer):
    check = answer["recommendation"]
    if check is None:
        return ("The supplied measurements do not support a specific diagnostic check. "
                "Review more telemetry before choosing a follow-up.")
    evidence = " and ".join(map(describe_evidence, answer["evidence"][check]))
    return f"{ACTIONS[check]}. Evidence in this window: {evidence}. {Q6_FOLLOW_UP[check]}"


def report_window(member, stamp, width, channels, feature_count):
    row = {
        "id": f"{member}:{stamp.isoformat()}:{width}",
        "channels": channels,
        "window_length": width,
        "cadence_s": CADENCE,
        "split": "report",
    }
    candidates = {entry["task"]: entry for entry in examples(row, sizes=(feature_count,))}
    if not candidates:
        return None

    q2 = answer_q2(candidates["Q2"])
    q4 = (answer_q4(candidates["Q4"]) if any(m["events"] for m in q2["measurements"])
          else {"prediction": "No qualifying dip to check for preceding changes.",
                "measurements": [], "anchor": None})
    q3 = (answer_q3(candidates["Q3"]) if "Q3" in candidates else
          {"prediction": "Fewer than two active GPUs supplied the requested metrics.",
           "measurements": []})
    q6 = answer_q6(dict(candidates["Q6"], channels=channels))
    q6["prediction"] = q6_report_text(q6)
    return {
        "start": stamp.isoformat(),
        "nominal_end_exclusive": (stamp + timedelta(seconds=width * CADENCE)).isoformat(),
        "samples": width,
        "cadence_s": CADENCE,
        "features": candidates["Q1"]["feature_ids"],
        "answers": {
            "Q1": answer_q1(candidates["Q1"]),
            "Q2": q2,
            "Q3": q3,
            "Q4": q4,
            "Q6": q6,
        },
    }


def read_report(archive, member, start, end, feature_count):
    host = re.search(r"_(htc-[a-z0-9]+)\.txt$", member)
    if not host:
        raise ValueError("Expected a Reveal recording member with an htc host suffix")
    if start >= end:
        raise ValueError("The end timestamp must be after the start timestamp")
    reports = []
    with ZipFile(archive) as source:
        inventory = {"host": host[1], "rows": 0}
        for stamp, width, channels in windows(source, source.getinfo(member), inventory, Counter()):
            if stamp >= end:
                break
            if stamp < start or stamp + timedelta(seconds=width * CADENCE) > end:
                continue
            report = report_window(member, stamp, width, channels, feature_count)
            if report is not None:
                reports.append(report)
    if not reports:
        raise ValueError("No complete Reveal windows with the requested features fit this range")
    return {"recording": member, "windows": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("member", help="Exact member path within the Reveal ZIP")
    parser.add_argument("--start", required=True, type=datetime.fromisoformat)
    parser.add_argument("--end", required=True, type=datetime.fromisoformat,
                        help="Exclusive bound for complete windows at nominal cadence")
    parser.add_argument("--features", type=int, choices=FEATURE_SETS, default=3)
    parser.add_argument("--json", action="store_true", help="Include structured measurements")
    args = parser.parse_args()
    try:
        report = read_report(args.archive, args.member, args.start, args.end, args.features)
    except (BadZipFile, OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")

    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(report["recording"])
    for window in report["windows"]:
        print(f'\n{window["start"]} to {window["nominal_end_exclusive"]} ({window["samples"]} samples)')
        for task, answer in window["answers"].items():
            print(f'{task} · {HEADINGS[task]}')
            print(answer["prediction"])


if __name__ == "__main__":
    main()
