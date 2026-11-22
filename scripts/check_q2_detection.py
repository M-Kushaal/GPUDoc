"""CPU-only artifact and scorer checks, including the actual model.batch path."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from model import batch
from prepare_q2_detection_pilot import LEAK_KEYS, PROMPT, digest_wave, reference
from score_q2_detection import read_rows, score


def check_scorer():
    truths = ["dip", "no dip", "no dip", "dip", "dip", "no dip"]
    guesses = ["  DIP\n", "No Dip", "dip", "no dip", "  ", "dip or no dip"]
    refs = {str(i): {"answer": word} for i, word in enumerate(truths)}
    preds = {str(i): {"prediction": word} for i, word in enumerate(guesses)}
    report = score(refs, preds)
    assert report["confusion_matrix"] == {"dip": {"dip": 1, "no dip": 1, "blank": 1, "invalid": 0},
                                           "no dip": {"dip": 1, "no dip": 1, "blank": 0, "invalid": 1}}
    assert report["blank"] == report["invalid"] == 1
    assert report["balanced_accuracy"] == report["dip_recall"] == report["no_dip_false_alarm_rate"] == 1/3
    refs = {str(i): {"answer": "dip" if i % 2 == 0 else "no dip",
                     "pair_id": str(i//2), "pair_role": "original" if i % 2 == 0 else "edited"} for i in range(4)}
    preds = {str(i): {"prediction": word} for i, word in enumerate(("dip", "no dip", "no dip", "dip"))}
    paired = score(refs, preds, pairs=True)["counterfactual"]
    assert (paired["pairs"], paired["both_correct"], paired["any_valid_flip"]) == (2, 1, 2)
    for changed in ({k: v for k,v in preds.items() if k != "0"}, dict(preds, extra={"prediction": "dip"})):
        try:
            score(refs, changed)
        except ValueError as exc:
            assert "ID mismatch" in str(exc)
        else:
            raise AssertionError("Allowed mismatched IDs")
    with TemporaryDirectory() as directory:
        path = Path(directory)/"duplicate.jsonl"
        path.write_text('{"id":"a","prediction":"dip"}\n' * 2)
        try:
            read_rows(path)
        except ValueError as exc:
            assert "duplicate ID" in str(exc)
        else:
            raise AssertionError("Allowed duplicate IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    check_scorer()
    stats = json.loads((args.dataset/"scaler.json").read_text())
    assert (args.source/"scaler.json").read_bytes() == (args.dataset/"scaler.json").read_bytes()
    assert (args.source/"scaler.json").read_bytes() == (args.dataset/"counterfactual/scaler.json").read_bytes()
    report = json.loads((args.dataset/"counts.json").read_text())
    train, val, probes = [list(read_rows(args.dataset/f).values()) for f in
                          ("train.jsonl", "validation.jsonl", "counterfactual/validation.jsonl")]
    for rows, split in ((train, "train"), (val, "validation")):
        labels = Counter(r["answer"] for r in rows)
        assert labels["dip"] == labels["no dip"] > 0
        assert labels == report[split]["labels"]
        for key in LEAK_KEYS:
            assert not ({r[key] for r in train} & {r[key] for r in val})
        assert len(rows) == len({r["single_waveform_hash"] for r in rows})
    pairs = defaultdict(list)
    for r in train + val + probes:
        assert report["group_splits"][r["group"]] == r["split"]
        assert r["question"] == PROMPT and len(r["channels"]) == 1
        assert r["window_length"] == report["window_length"]
        assert all(r.get(k) for k in ("id", "source", "task", "group", "answer", "provenance"))
        ch = next(iter(r["channels"].values()))
        assert digest_wave(ch["raw"]) == r["single_waveform_hash"]
        result = reference(ch["raw"], r["cadence_s"])
        assert result == r["reference"] and result["label"] == r["answer"]
        scale = stats[ch["scaler_key"]]
        assert ch["z"] == [(v-scale["mean"])/scale["scale"] for v in ch["raw"]]
        model_in = batch(r, stats)[0]
        assert "answer" not in model_in and model_in["post_prompt"] == PROMPT
        assert model_in["time_series"].shape == (1, r["window_length"])
        torch.testing.assert_close(model_in["time_series"][0], torch.tensor(ch["z"], dtype=torch.float32))
        assert batch(r, stats, "<eos>")[0]["answer"] == r["answer"] + "<eos>"
        if "pair_id" in r:
            pairs[r["pair_id"]].append(r)
    val_map = {r["original_id"]: r for r in val}
    train_hashes = {r["single_waveform_hash"] for r in train}
    for rows in pairs.values():
        assert len(rows) == 2
        a, b = sorted(rows, key=lambda r: r["pair_role"] != "original")
        assert (a["pair_role"], b["pair_role"]) == ("original", "edited")
        assert a["answer"] != b["answer"] and a["original_id"] == b["original_id"]
        assert a["channels"] == val_map[a["original_id"]]["channels"]
        raw_a = next(iter(a["channels"].values()))["raw"]
        raw_b = next(iter(b["channels"].values()))["raw"]
        positions = [i for i, (x, y) in enumerate(zip(raw_a, raw_b)) if x != y]
        assert raw_a[:10] == raw_b[:10] and positions == b["edited_indices"]
        assert b["edit_interval"] == [positions[0], positions[-1] + 1]
        assert all(r["single_waveform_hash"] not in train_hashes for r in rows)
    assert len(pairs) == report["counterfactual"]["pairs"]
    print(f"Passed scorer fixtures and real CPU batching: {len(train)} train, {len(val)} validation, {len(pairs)} pairs")


if __name__ == "__main__":
    main()
