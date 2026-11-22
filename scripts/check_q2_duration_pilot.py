"""Verify every duration pilot row with real CPU model batching."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import zipfile

import torch

from check_q2_detection import check_scorer
from model import batch
from prepare_q2_detection_pilot import PROMPT, digest_wave, reference
from prepare_q2_duration_pilot import overlaps
from score_q2_detection import read_rows
from score_q2_duration_pilot import compare


def check_pairs(rows):
    by_pair = defaultdict(dict)
    for r in rows:
        assert r["drop_samples"] not in by_pair[r["pair_id"]]
        by_pair[r["pair_id"]][r["drop_samples"]] = r
    assert len({r["single_waveform_hash"] for r in rows}) == len(rows)
    assert len({r["run"] for r in rows}) == len(by_pair)
    for members in by_pair.values():
        assert set(members) == {4, 5}
        a, b = members[4], members[5]
        for field in ("question", "split", "group", "run", "source_member", "original_id",
                      "onset", "depth_pp", "edit_index", "source_waveform_hash",
                      "four_sample_hash", "five_sample_hash"):
            assert a[field] == b[field]
        low, high = (next(iter(r["channels"].values()))["raw"] for r in (a, b))
        onset, edit = a["onset"], a["edit_index"]
        assert 10 <= onset and edit == onset+4
        assert low[:10] == high[:10]
        assert [i for i, (x, y) in enumerate(zip(low, high)) if x != y] == [edit]
        baseline = a["reference"]["baseline"]
        assert baseline == b["reference"]["baseline"]
        depth = baseline - high[onset]
        assert math.isclose(depth, a["depth_pp"], abs_tol=1e-10)
        assert high[onset:onset+5] == [high[onset]]*5
        assert low[onset-1] > baseline-20 and low[onset+5] > baseline-20
        assert low[edit] > baseline-20 >= high[edit]
        assert a["answer"] == "no dip" and b["answer"] == "dip"
        assert not a["reference"]["events"]
        assert [(e["start"], e["end"]) for e in b["reference"]["events"]] == [(onset,onset+5)]
        assert a["single_waveform_hash"] == a["four_sample_hash"]
        assert b["single_waveform_hash"] == b["five_sample_hash"]
    return len(by_pair)


def check_archive_sources(archive_path, rows):
    by_pair = defaultdict(list)
    for row in rows:
        by_pair[row["pair_id"]].append(row)
    with zipfile.ZipFile(archive_path) as archive:
        for pair in by_pair.values():
            first = pair[0]
            timestamp = datetime.fromisoformat(first["start_timestamp"])
            feature = next(iter(first["channels"]))
            gpu = feature.split("_", 1)[0].removeprefix("gpu")
            with archive.open(first["source_member"]) as stream:
                reader = csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t")
                header = next(reader)
                indexes = [i for i, name in enumerate(header)
                           if name.startswith(f"GPU: utilization.gpu.{gpu}.")]
                assert len(indexes) == 1
                column = indexes[0]
                original = []
                for raw in reader:
                    if original or datetime.fromisoformat(raw[0]) == timestamp:
                        original.append(float(raw[column]))
                        if len(original) == 256:
                            break
            assert len(original) == 256 and digest_wave(original) == first["source_waveform_hash"]
            for row in pair:
                edited = row["channels"][feature]["raw"]
                start = row["onset"]
                assert original[:start] == edited[:start] and original[start+5:] == edited[start+5:]
                assert sum(abs(a-b) for a,b in zip(original, edited)) <= row["source_edit_cost_pp"] + 1e-9
    print(f"Verified all {len(by_pair)} source waveforms in the original Reveal archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--archive", type=Path, help="also check every source waveform against Reveal_GPU.zip")
    args = parser.parse_args()
    assert not torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=''"
    check_scorer()
    data, old = args.dataset, args.previous
    for relative in ("validation.jsonl", "counterfactual/validation.jsonl"):
        assert (data/relative).read_bytes() == (old/relative).read_bytes()
    assert (data/"train.jsonl").read_bytes().startswith((old/"train.jsonl").read_bytes())
    for sub in (".", "counterfactual", "duration_probe"):
        assert (data/sub/"scaler.json").read_bytes() == (args.source/"scaler.json").read_bytes()
    stats = json.loads((data/"scaler.json").read_text())
    manifest = json.loads((args.source/"manifest.json").read_text())
    counts = json.loads((data/"counts.json").read_text())
    corpus = {k: read_rows(data/p) for k, p in (
        ("train", "train.jsonl"), ("real_validation", "validation.jsonl"),
        ("original_probe", "counterfactual/validation.jsonl"), ("duration_probe", "duration_probe/validation.jsonl"))}
    for key, items in corpus.items():
        for r in items.values():
            assert r["split"] == ("train" if key == "train" else "validation")
            assert manifest["group_splits"][r["group"]] == r["split"]
            assert r["question"] == PROMPT and len(r["channels"]) == 1
            assert all(r.get(k) for k in ("id", "source", "task", "group", "answer", "provenance"))
            channel = next(iter(r["channels"].values()))
            raw = channel["raw"]
            assert len(raw) == r["window_length"] == 256 and all(0 <= v <= 100 for v in raw)
            assert digest_wave(raw) == r["single_waveform_hash"]
            assert reference(raw, r["cadence_s"]) == r["reference"]
            assert r["answer"] == r["reference"]["label"]
            scale = stats[channel["scaler_key"]]
            assert channel["z"] == [(v-scale["mean"])/scale["scale"] for v in raw]
            inputs = batch(r, stats)[0]
            assert set(inputs) == {"pre_prompt", "time_series", "time_series_text", "post_prompt"}
            assert inputs["post_prompt"] == PROMPT and inputs["time_series"].shape == (1, 256)
            torch.testing.assert_close(inputs["time_series"][0], torch.tensor(channel["z"], dtype=torch.float32))
            assert batch(r, stats, "<eos>")[0]["answer"] == r["answer"]+"<eos>"
        if key != "train":
            verified = overlaps(corpus["train"].values(), items.values())
            assert not any(verified.values()) and verified == counts["train_eval_overlap"][key]
    train_pairs = [r for r in corpus["train"].values() if "drop_samples" in r]
    assert check_pairs(train_pairs) == counts["train_pairs"]["pairs"]
    assert check_pairs(list(corpus["duration_probe"].values())) == counts["heldout_pairs"]["pairs"]
    keys = list(corpus)[1:]
    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            assert overlaps(corpus[a].values(), corpus[b].values()) == counts["eval_overlap"][f"{a}/{b}"]
    labels = Counter(r["answer"] for r in corpus["train"].values())
    assert labels["dip"] == labels["no dip"] and labels == counts["training_labels"]
    # Dry-score known labels through the reporting layer without model inference.
    for key, mode in zip(keys, ("real", "original-probe", "duration")):
        refs = corpus[key]
        result = compare(refs, {i: dict(r, prediction=r["answer"]) for i, r in refs.items()}, mode)
        assert result["balanced_accuracy"] == 1
        if mode != "real":
            assert result["counterfactual"]["both_correct_rate"] == 1
    if args.archive:
        check_archive_sources(args.archive, train_pairs + list(corpus["duration_probe"].values()))
    print("All CPU batching, leakage, preserved file, scoring, and pair-edit checks passed:",
          {k: len(v) for k, v in corpus.items()})


if __name__ == "__main__":
    main()
