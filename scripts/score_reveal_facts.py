"""Conservative template-based factual scoring with explicit parser coverage."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from reveal_labels import ACTIONS, feature_name, operator_text


def norm(text):
    return " ".join(text.lower().replace("°c", "degc").split())


def clauses(text, name):
    # Split at feature starts, preserving decimal points in numeric readings.
    chunks = re.split(r"(?=GPU \d+ (?:utilization|power draw|temperature|SM clock|memory))", text)
    return [chunk for chunk in chunks if norm(chunk).startswith(norm(name) + " ")]


def classify(text, task):
    s = norm(text)
    if "insufficient" in s:
        return "insufficient_evidence"
    if task == "Q4":
        if "no sustained change" in s:
            return "no_qualifying_change"
        if re.search(r"\b(fell|rose) by [\d.]+", s):
            return "changed"
    else:
        statuses = set()
        if re.search(r"\b(fell|decreased|declined)\b", s): statuses.add("down")
        if re.search(r"\b(rose|increased)\b", s): statuses.add("up")
        if re.search(r"stayed (roughly steady|flat|within)", s): statuses.add("stable")
        if len(statuses) == 1:
            return statuses.pop()
    return None


def score_row(row, prediction):
    text = prediction["prediction"]
    s = norm(text)
    task = row["task"]
    ref = row["reference"]
    result = {}
    if task == "Q2":
        positive = any(f.get("events") for f in ref["rows"])
        negative = "no qualifying utilization dips were observed" in s
        detected = bool(re.search(r"(dipped at|was already low at) [\d.]+ s", s))
        parsed = negative != detected
        events = re.findall(r"(?:dipped at|was already low at) ([\d.]+) s and stayed low for (?:at least )?([\d.]+) s", s)
        expected = [(e["start_s"], e["duration_s"]) for f in ref["rows"] for e in f.get("events", [])]
        correct_events = sum(
            any(abs(float(a)-start)<1e-6 and abs(float(b)-duration)<1e-6 for a,b in events)
            for start,duration in expected)
        result.update(positive=positive, parsed=parsed,
                      predicted_positive=detected if parsed else None,
                      reference_events=len(expected), exact_time_duration_events=correct_events)
    elif task == "Q6":
        hits = [key for key,action in ACTIONS.items() if norm(action) in s]
        abstain = "enough evidence to recommend" in s or "insufficient evidence" in s
        parsed = len(hits)==1 and not abstain or not hits and abstain
        guess = hits[0] if len(hits)==1 and not abstain else None
        allowed = [ref["preferred"], *ref["alternatives"]]
        result.update(parsed=bool(parsed), predicted_check=guess,
                      reference_check=ref["preferred"],
                      acceptable=bool(parsed) and guess in allowed)
    else:
        facts = []
        for fact in ref["rows"]:
            if task == "Q3":
                # Exact canonical per-feature statement is a conservative factual match.
                sentence = operator_text(dict(row, answer_code=""), {"rows":[fact]})
                match = norm(sentence) in s
                facts.append(dict(status=fact["status"], exact_fact=match))
                continue
            name = feature_name(fact)
            parts = clauses(text, name)
            statuses = {classify(part,task) for part in parts} - {None}
            guess = next(iter(statuses)) if len(statuses)==1 else None
            sentence = operator_text(dict(row,answer_code=""),{"rows":[fact]})
            # Full canonical feature wording verifies values and units together.
            facts.append(dict(feature=fact["feature"], status=fact["status"],
                              predicted_status=guess, status_correct=guess==fact["status"],
                              exact_fact=norm(sentence) in s))
        result["facts"] = facts
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("references",type=Path)
    p.add_argument("run",type=Path)
    args=p.parse_args()
    refs={r["id"]:r for r in map(json.loads,args.references.open())}
    reports={}
    review=[]
    for mode in ("frozen","sft"):
        rows=list(map(json.loads,(args.run/f"{mode}.jsonl").open()))
        assert len(rows)==len(refs) and {r["id"] for r in rows}==refs.keys()
        counts=defaultdict(Counter)
        for pred in rows:
            row=refs[pred["id"]]
            assert pred["answer"]==row["answer"] and pred["question"]==row["question"]
            outcome=score_row(row,pred)
            c=counts[row["task"]]
            c["examples"]+=1
            task=row["task"]
            if task=="Q2":
                positive=outcome["positive"]
                c["positive" if positive else "negative"]+=1
                c["parsed"]+=outcome["parsed"]
                c["true_positive"]+=positive and outcome["predicted_positive"] is True
                c["false_positive"]+=not positive and outcome["predicted_positive"] is True
                c["true_negative"]+=not positive and outcome["predicted_positive"] is False
                c["reference_events"]+=outcome["reference_events"]
                c["exact_time_duration_events"]+=outcome["exact_time_duration_events"]
            elif task=="Q6":
                c["parsed"]+=outcome["parsed"]
                c["acceptable"]+=outcome["acceptable"]
                c["positive" if outcome["reference_check"] else "abstention"]+=1
                c["positive_correct" if outcome["reference_check"] else "abstention_correct"]+=outcome["acceptable"]
            else:
                for fact in outcome["facts"]:
                    c["features"]+=1
                    c["exact_fact"]+=fact["exact_fact"]
                    c["reference_"+fact["status"]]+=1
                    if task!="Q3":
                        c["status_parsed"]+=fact["predicted_status"] is not None
                        c["status_correct"]+=fact["status_correct"]
            review.append(dict(model=mode,id=row["id"],task=task,feature_count=row["feature_count"],
                               reference=row["reference"],answer=row["answer"],
                               prediction=pred["prediction"],assessment=outcome))
        reports[mode]={k:dict(v) for k,v in counts.items()}
    (args.run/"factual-parser-metrics.json").write_text(json.dumps(reports,indent=2)+"\n")
    with (args.run/"factual-review.jsonl").open("w") as f:
        for row in review: print(json.dumps(row),file=f)
    print(json.dumps(reports,indent=2))


if __name__=="__main__":
    main()
