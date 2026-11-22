"""Report Q2 metrics for one evaluation set and reject mismatched references."""
import argparse
import json
from pathlib import Path

from score_q2_detection import parse, read_rows, score


def compare(refs, predictions, kind):
    report = score(refs, predictions, pairs=kind != "real")
    for key, ref in refs.items():
        prediction = predictions[key]
        if any(prediction.get(field) != ref[field] for field in ("question", "answer")):
            raise ValueError(f"Saved prompt or target differs for {key}")
    if kind == "real":
        negative = [k for k, r in refs.items() if r["answer"] == "no dip"
                    and r["reference"].get("near_miss") == "short_drop"]
        outcomes = [parse(predictions[k].get("prediction")) for k in negative]
        n = len(outcomes)
        report["short_drop_negatives"] = dict(total=n, false_alarms=outcomes.count("dip"),
            false_alarm_rate=outcomes.count("dip")/n if n else None,
            blank=outcomes.count("blank"), invalid=outcomes.count("invalid"))
    if kind == "duration":
        if any(r.get("drop_samples") != (5 if r["answer"] == "dip" else 4) for r in refs.values()):
            raise ValueError("Duration rows do not match the four/five rule")
        report["four_sample_false_alarm_rate"] = report["no_dip_false_alarm_rate"]
        report["five_sample_recall"] = report["dip_recall"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("real", "original-probe", "duration"))
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--prior-score", type=Path,
                        help="Verify the saved legacy scores before reusing old predictions")
    args = parser.parse_args()
    try:
        report = compare(read_rows(args.references), read_rows(args.predictions), args.kind)
        if args.prior_score:
            prior = json.loads(args.prior_score.read_text())
            required = {"confusion_matrix", "balanced_accuracy", "blank", "invalid"}
            if args.kind != "real":
                required.add("counterfactual")
            if not required <= prior.keys() or any(report.get(k) != v for k, v in prior.items()):
                raise ValueError(f"Saved prior score differs from recomputed metrics: {args.prior_score}")
    except (KeyError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
