"""Audit Reveal paragraph predictions, retaining ambiguous answers for review.

This scorer reports output quality and exact-text agreement. It does not infer
numerical correctness from free-form prose.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def normalize(text):
    return " ".join(text.split()).casefold()


def audit(row, prediction):
    text = prediction.get("prediction")
    if not isinstance(text, str):
        raise ValueError(f"{row['id']}: prediction must be a string")
    stripped = text.strip()
    blank = not stripped
    # Alphabetic prose is required by the paragraph answer contract.
    no_prose = bool(stripped) and not re.search(r"[A-Za-z]{3}", stripped)
    tokens = stripped.split()
    repetitive = len(tokens) >= 20 and len(set(tokens)) / len(tokens) < .15
    flags = []
    if no_prose:
        flags.append("no_prose")
    if repetitive:
        flags.append("repetitive")
    if stripped and not re.search(r'[.!?]["\u201d\u2019]*$', stripped):
        flags.append("unfinished_sentence")
    generated = prediction.get("generated_tokens")
    limit = prediction.get("max_new_tokens")
    hit_cap = (isinstance(generated, int) and isinstance(limit, int)
               and generated >= limit)
    exact = bool(stripped) and normalize(text) == normalize(row["answer"])
    return dict(
        blank=blank, malformed=no_prose or repetitive,
        possible_truncation=hit_cap or "unfinished_sentence" in flags,
        token_cap_hit=hit_cap,
        truncation_metadata_available=isinstance(generated, int) and isinstance(limit, int),
        exact_text=exact, flags=flags,
        needs_review=not blank and not exact,
    )


def score(reference_path, prediction_path, output):
    predictions = {}
    with prediction_path.open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in predictions:
                raise ValueError(f"{prediction_path}:{number}: invalid or duplicate ID")
            predictions[key] = row
    if not predictions:
        raise ValueError("No predictions")
    references = {}
    seen = set()
    with reference_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if key in seen:
                raise ValueError(f"Duplicate reference ID {key}")
            seen.add(key)
            if key in predictions:
                references[key] = row
    if references.keys() != predictions.keys():
        raise ValueError("Prediction IDs absent from reference file")
    # A prediction subset is allowed, but explicitly declared in the report.
    groups = defaultdict(Counter)
    reviews = []
    for key, pred in predictions.items():
        row = references[key]
        for field in ("answer", "question", "task"):
            if field in pred and pred[field] != row[field]:
                raise ValueError(f"{key}: reference mismatch in {field}")
        result = audit(row, pred)
        for bucket in ("overall", f"task/{row['task']}",
                       f"features/{row['feature_count']}",
                       f"task_features/{row['task']}/{row['feature_count']}"):
            counts = groups[bucket]
            counts["rows"] += 1
            for field, value in result.items():
                if isinstance(value, bool):
                    counts[field] += value
        if result["needs_review"]:
            reviews.append(dict(id=key, task=row["task"], feature_count=row["feature_count"],
                                question=row["question"], answer=row["answer"],
                                reference=row["reference"], prediction=pred["prediction"],
                                audit=result))
    report = dict(reference_rows=len(seen), prediction_rows=len(predictions),
                  subset=len(predictions) != len(seen),
                  interpretation="Malformed and truncation flags are heuristics. Nonexact prose requires factual review.",
                  by_group={key: dict(counts, blank_rate=counts["blank"]/counts["rows"],
                                      exact_text_rate=counts["exact_text"]/counts["rows"])
                            for key, counts in sorted(groups.items())})
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "review.jsonl").open("w") as stream:
        for row in reviews:
            print(json.dumps(row), file=stream)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        score(args.references, args.predictions, args.out)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
