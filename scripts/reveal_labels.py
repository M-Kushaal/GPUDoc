"""Generate deterministic Reveal references from aligned, regular windows.

Run: python scripts/reveal_labels.py < windows.jsonl > labeled.jsonl
Each row has task, channels ({feature_id: {metric, raw}}), and window_length.
Q1/Q2/Q4 take ordered feature_ids, Q4 also takes anchor_feature, and Q3
takes ordered metrics and peers ({gpu_id: {metric: feature_id}}).
Q6 takes findings ({check_id: [verified measurement IDs]}) and a boolean
coverage_complete produced by the measurement rules. Null readings are missing.
"""
import json
import math
import sys
from statistics import median

# Reveal field, reading unit, delta unit, deadband, peer tie tolerance.
METRICS = {
    "gpu_util": ("utilization.gpu", "%", "pp", 5, 1),
    "gpu_power": ("power.draw", "W", "W", 5, 1),
    "gpu_temp": ("temperature.gpu", "degC", "degC", 2, 0.5),
    "gpu_clock": ("clocks.current.sm", "MHz", "MHz", 30, 10),
    "gpu_mem_used": ("memory.used", "MiB", "MiB", 256, 32),
    "gpu_mem_util": ("utilization.memory", "%", "pp", 5, 1),
    "gpu_mem_clock": ("clocks.current.memory", "MHz", "MHz", 30, 10),
    "gpu_mem_temp": ("temperature.memory", "degC", "degC", 2, 0.5),
    "gpu_fan": ("fan.speed", "%", "pp", 5, 1),
    "gpu_graphics_clock": ("clocks.current.graphics", "MHz", "MHz", 30, 10),
}
FEATURE_SETS = {size: tuple(METRICS)[:size] for size in (3, 5, 7, 10)}
CHECKS = (
    "CHECK_THERMAL_LIMITS", "CHECK_BATCH_DELIVERY", "CHECK_CLOCK_POLICY",
    "CHECK_MEMORY_FOOTPRINT", "CHECK_DEVICE_SKEW",
)


def series(row, feature):
    channel = row["channels"].get(feature, {})
    size = row["window_length"]
    raw = channel.get("raw", [None] * size)
    if len(raw) != size:
        raise ValueError(f"{feature}: expected {size} aligned samples")
    return [v if type(v) in (int, float) and math.isfinite(v) else None for v in raw]


def direction(delta, band):
    return "up" if delta > band else "down" if delta < -band else "stable"


def measure(values, metric):
    _, _, unit, band, _ = METRICS[metric]
    result = dict(unit=unit, deadband=band, status="insufficient_evidence")
    if len(values) >= 2 and None not in values:
        half = len(values) // 2
        before, after = median(values[:half]), median(values[-half:])
        delta = after - before
        result.update(before=before, after=after, delta=delta, status=direction(delta, band))
    return result


def dips(values, cadence):
    baseline = median(values[:10]) if len(values) >= 10 and None not in values[:10] else None
    events = []
    start = None
    if baseline is not None:
        for i in range(10, len(values) + 1):
            active = i < len(values) and values[i] is not None and baseline - values[i] >= 20
            if active and start is None:
                start = i
            elif not active and start is not None:
                if i - start >= 5:
                    events.append(dict(start=start, end=i, start_s=start * cadence,
                                       duration_s=(i - start) * cadence,
                                       right_censored=i == len(values) or values[i] is None,
                                       left_censored=start == 10 or values[start - 1] is None))
                start = None
    return dict(baseline=baseline, events=events, complete=len(values) >= 15 and None not in values,
                count=len(events), recurred=len(events) > 1)


def compare(row, metric):
    measurements = {}
    for gpu, features in sorted(row["peers"].items()):
        feature = features.get(metric)
        if feature in row["channels"] and row["channels"][feature]["metric"] != metric:
            raise ValueError(f"{gpu}: {feature} does not map to {metric}")
        measurements[gpu] = measure(series(row, feature), metric)
    result = dict(metric=metric, devices=measurements, status="insufficient_evidence")
    if len(measurements) < 2 or any("delta" not in m for m in measurements.values()):
        return result
    changed = {gpu: abs(m["delta"]) for gpu, m in measurements.items() if m["status"] != "stable"}
    if not changed:
        return dict(result, status="neither_changed")
    largest = max(changed.values())
    tied = [gpu for gpu, magnitude in changed.items() if largest - magnitude <= METRICS[metric][4]]
    if len(tied) > 1:
        return dict(result, status="tie", tied=tied)
    winner = tied[0]
    return dict(result, status="winner", winner=winner,
                delta=measurements[winner]["delta"], unit=measurements[winner]["unit"])


def precursor(values, metric, anchor, cadence):
    _, _, unit, band, _ = METRICS[metric]
    history = values[anchor - 20:anchor] if anchor is not None and anchor >= 20 else []
    if len(history) != 20 or None in history:
        return dict(status="insufficient_evidence", unit=unit)
    baseline = median(history[:5])
    deltas = [median(history[i - 2:i + 1]) - baseline for i in range(7, 20)]
    for i in range(len(deltas) - 2):
        status = direction(deltas[i], band)
        if status != "stable" and all(direction(d, band) == status for d in deltas[i:i + 3]):
            onset = anchor - 20 + 7 + i
            return dict(status="changed", direction=status, delta=deltas[i], unit=unit,
                        onset=onset, lead_s=(anchor - onset) * cadence)
    return dict(status="no_qualifying_change", unit=unit)


NAMES = dict(zip(METRICS, (
    "GPU utilization", "power draw", "GPU temperature", "SM clock",
    "GPU memory used", "GPU memory utilization", "memory clock",
    "memory temperature", "fan speed", "graphics clock",
)))
ACTIONS = dict(zip(CHECKS, (
    "Check thermal throttle indicators, cooling, and clock policy",
    "Check batch delivery and step timing",
    "Check requested clocks, power caps, and throttle reasons",
    "Check allocation history and memory pressure",
    "Check per-device workload placement and synchronization",
)))


def feature_name(fact):
    feature, metric = fact["feature"], fact["metric"]
    device = feature.split("_", 1)[0]
    return f"GPU {device.removeprefix('gpu').removeprefix('g')} {NAMES[metric].removeprefix('GPU ')}" if device.removeprefix("gpu").removeprefix("g").isdigit() else f"{NAMES[metric]} ({feature})"


def describe_evidence(evidence):
    feature, _, trend = evidence.partition(":")
    for metric in METRICS:
        if feature.endswith("_" + metric) and trend in {"up", "down"}:
            name = feature_name(dict(feature=feature, metric=metric))
            return f"{name} {'rose' if trend == 'up' else 'fell'}"
    return evidence


def operator_text(row, reference):
    task, facts = row["task"], reference["rows"]
    if task == "Q6":
        check = reference["preferred"]
        if check is None:
            return "I don't have enough evidence to recommend a specific check."
        return ACTIONS[check] + ". " + " and ".join(
            describe_evidence(evidence)
            for evidence in reference["evidence"][check]
        ) + " in this window."
    lines = []
    if task == "Q1":
        priority = {"up": 0, "down": 0, "stable": 1, "insufficient_evidence": 2}
        facts = sorted(facts, key=lambda fact: priority[fact["status"]])
    for fact in facts:
        status = fact.get("status")
        name = NAMES[fact["metric"]] if task == "Q3" else feature_name(fact)
        name = name[0].upper() + name[1:]
        if status == "insufficient_evidence":
            lines.append(f"There are insufficient readings to assess {name}.")
        elif task == "Q1":
            unit = METRICS[fact["metric"]][1]
            before, after = (f"{fact[k]:.2f}".rstrip("0").rstrip(".") for k in ("before", "after"))
            unit = "°C" if unit == "degC" else unit
            sep = "" if unit == "%" else " "
            if status == "stable":
                lines.append(f"{name} stayed roughly steady, moving from {before}{sep}{unit} to {after}{sep}{unit}.")
            else:
                change = "an increase" if status == "up" else "a decrease"
                verb = "rose" if status == "up" else "fell"
                delta_unit = {"pp": "percentage points", "degC": "°C"}.get(fact["unit"], fact["unit"])
                lines.append(f"{name} {verb} from {before}{sep}{unit} to {after}{sep}{unit}, {change} of {abs(fact['delta']):.1f} {delta_unit}.")
        elif task == "Q2" and fact.get("events"):
            for event in fact["events"]:
                start = f"was already low at {event['start_s']:g} s" if event["left_censored"] else f"dipped at {event['start_s']:g} s"
                duration = f"stayed low for at least {event['duration_s']:g} s" if event["right_censored"] or event["left_censored"] else f"stayed low for {event['duration_s']:g} s"
                lines.append(f"{name} {start} and {duration}.")
            if fact["recurred"]:
                lines.append(f"Multiple dips were observed for {name}.")
            elif fact["complete"]:
                lines.append(f"No repeat dip was observed in this window for {name}.")
            else:
                lines.append(f"Gaps in the readings make recurrence uncertain for {name}.")
        elif task == "Q2" and fact["eligible"] and not fact["complete"]:
            lines.append(f"There are insufficient readings to determine whether {name.lower()} dipped.")
        elif task == "Q3":
            if status == "winner":
                verb = "rose" if fact["delta"] > 0 else "fell"
                lines.append(f"{fact['winner'].replace('gpu', 'GPU ')} showed the largest change in {name.lower()}, which {verb} by {abs(fact['delta']):.1f} {fact['unit']}.")
            elif status == "tie":
                lines.append(f"The largest changes in {name.lower()} were tied between {', '.join(fact['tied'])}.")
            else:
                lines.append(f"{name} stayed within the stability threshold on all compared GPUs.")
        elif task == "Q4":
            if status == "changed":
                verb = "rose" if fact["delta"] > 0 else "fell"
                lines.append(f"{name} {verb} by {abs(fact['delta']):.1f} {fact['unit']} starting {fact['lead_s']:g} s before the utilization dip.")
            else:
                lines.append(f"{name} showed no sustained change before the utilization dip.")
    if task == "Q2" and not lines:
        if row["answer_code"] == "NO_QUALIFYING_EVENTS":
            return "No qualifying utilization dips were observed."
        return "There are insufficient readings to determine whether utilization dipped."
    return " ".join(lines)


def finish(row, reference, answer_code):
    task = row["task"]
    facts = reference["rows"]
    metrics = dict.fromkeys(f["metric"] for f in facts)
    thresholds = ", ".join(f"{NAMES[m]} ±{METRICS[m][3]} {METRICS[m][2]}" for m in metrics)
    ties = ", ".join(f"{NAMES[m]} {METRICS[m][4]} {METRICS[m][2]}" for m in metrics)
    question = {
        "Q1": f"Compare the median of the first and second halves. Treat these thresholds as inclusive for stability: {thresholds}. Lead with changes beyond the stability threshold. Give one sentence per requested feature with the before and after readings and describe the change.",
        "Q2": "Use the first 10 samples as the utilization baseline (their median). From sample 10 onward, count dips at least 20 percentage points below baseline for at least five consecutive samples. Describe timing, observed duration, recurrence and any uncertainty at window edges or gaps.",
        "Q3": f"Compare each GPU's first-half and second-half medians. Use these inclusive stability thresholds: {thresholds}. For each metric, report the GPU with the largest absolute change and its signed change, or report stability, a tie, or insufficient evidence. Tie tolerances among GPUs beyond the stability threshold: {ties}.",
        "Q4": f"Look at the 20 samples before the utilization dip. Compare the first five samples' median with rolling three-sample medians over the remaining samples. Require three consecutive crossings in the same direction beyond these thresholds: {thresholds}. For each feature, describe any sustained change and how early it began, or say there was no qualifying change or insufficient evidence.",
        "Q6": "Given the measured changes and diagnostic catalog, recommend one follow-up check and explain which readings support it. Say when there is insufficient evidence.",
    }[task]
    question += " Write your answer as a short paragraph in plain English."
    if task == "Q4" and reference["anchor"] is not None:
        question += f" The utilization dip starts at sample {reference['anchor']} (zero-based)."
    if task in {"Q1", "Q2", "Q4"}:
        question += " Requested features: " + ", ".join(row["feature_ids"]) + "."
    if task == "Q3":
        question += " Compare " + ", ".join(sorted(row["peers"])) + " for " + ", ".join(metrics) + "."
    result = dict(row, question=question, reference=reference, answer_code=answer_code)
    return dict(result, answer=operator_text(result, reference))


def label(row):
    task = row["task"]
    cadence = row.get("cadence_s", 0.1)
    if not math.isfinite(cadence) or cadence <= 0:
        raise ValueError("cadence_s must be positive and finite")
    lines, facts = [], []
    reference = {"rows": facts, "provenance": "deterministic_rule"}
    if task == "Q6":
        findings = row["findings"]
        eligible = [check for check in CHECKS if findings.get(check)]
        preferred = eligible[0] if eligible else None
        reference.update(preferred=preferred, alternatives=eligible[1:],
                         evidence={check: sorted(set(findings[check])) for check in eligible},
                         coverage_complete=row["coverage_complete"], provenance="provisional_rule")
        answer = ("INSUFFICIENT_EVIDENCE" if preferred is None else
                  preferred + " | " + ", ".join(reference["evidence"][preferred]))
        return finish(row, reference, answer)
    if task == "Q3":
        for metric in row["metrics"]:
            fact = compare(row, metric)
            facts.append(fact)
            status = fact["status"]
            if status == "winner":
                lines.append(f"{metric} | {fact['winner']} | {fact['delta']:+.1f} {fact['unit']}")
            elif status == "tie":
                lines.append(f"{metric} | tie | {','.join(fact['tied'])}")
            else:
                lines.append(f"{metric} | {status}")
    elif task in {"Q1", "Q2", "Q4"}:
        anchor = None
        if task == "Q4":
            anchor_feature = row["anchor_feature"]
            if row["channels"].get(anchor_feature, {}).get("metric") != "gpu_util":
                raise ValueError("Q4 requires a GPU utilization anchor waveform")
            anchor_dips = dips(series(row, anchor_feature), cadence)
            if anchor_dips["events"] and anchor_dips["baseline"] is not None:
                first = anchor_dips["events"][0]
                if not first["left_censored"] and None not in series(row, anchor_feature)[:first["start"]]:
                    anchor = first["start"]
            reference["anchor"] = anchor
        for feature in row["feature_ids"]:
            metric = row.get("feature_metrics", {}).get(feature) or row["channels"][feature]["metric"]
            values = series(row, feature)
            if task == "Q1":
                fact = measure(values, metric)
                line = f"{feature} | {fact['status']}"
                if "delta" in fact:
                    line += f" | {fact['delta']:+.1f} {fact['unit']}"
                lines.append(line)
            elif task == "Q2":
                fact = dict(eligible=metric == "gpu_util")
                if fact["eligible"]:
                    fact.update(dips(values, cadence))
                    if fact["events"]:
                        events = "; ".join(f"[{e['start']},{e['end']}) start={e['start_s']:.3g}s,"
                                           f"duration={e['duration_s']:.3g}s" for e in fact["events"])
                        recurrence = ("yes" if fact["recurred"] else
                                      "no" if fact["complete"] else "unknown")
                        lines.append(f"{feature} | {events} | count={fact['count']} | recurred={recurrence}")
            else:
                fact = precursor(values, metric, anchor, cadence)
                line = f"{feature} | {fact['status']}"
                if fact["status"] == "changed":
                    line += f" | {fact['delta']:+.1f} {fact['unit']} | lead={fact['lead_s']:.3g}s"
                lines.append(line)
            facts.append(dict(fact, feature=feature, metric=metric))
    else:
        raise ValueError(f"Unsupported task: {task}")
    if task == "Q2" and not lines:
        eligible = [fact for fact in facts if fact["eligible"]]
        lines.append("NO_QUALIFYING_EVENTS" if eligible and all(f["complete"] for f in eligible)
                     else "INSUFFICIENT_EVIDENCE")
    return finish(row, reference, "\n".join(lines))


if __name__ == "__main__":
    for line_number, line in enumerate(sys.stdin, 1):
        if line.strip():
            try:
                print(json.dumps(label(json.loads(line)), allow_nan=False))
            except (KeyError, ValueError, TypeError) as exc:
                sys.exit(f"Line {line_number}: {exc}")
