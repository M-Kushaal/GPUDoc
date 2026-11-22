"""Verify converted Reveal rows and count OpenTSLM context tokens without weights."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations, zip_longest
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from model import batch
from reveal_labels import FEATURE_SETS, METRICS, finish, operator_text
from reveal_waveform_only import (ANCHOR, Q4_PRE, SPLITS, expected_q6_question, inputs, loads,
                                 q4_reference, q6_reference, require, wave_digest)


class Context:
    """Match upstream per-text BOS handling and one embedding per 4 samples."""
    patch = 4
    max_patches = 1024

    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True, local_files_only=True)
        config = json.loads((path/"config.json").read_text())
        self.limit = min(config["max_position_embeddings"], self.tokenizer.model_max_length)
        self.eos = self.tokenizer.eos_token
        self.tokenizer_files = {name: hashlib.sha256((path/name).read_bytes()).hexdigest()
                                for name in ("config.json", "tokenizer.json", "tokenizer_config.json")}
        require(bool(self.eos), "Tokenizer has no eos_token")

    @lru_cache(maxsize=16384)
    def tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))

    def text(self, row, stats):
        captions = []
        for name, ch in row["channels"].items():
            scale = stats[ch.get("scaler_key", row["source"]+"/"+name)]
            captions.append(f"{name} ({ch['unit']}); physical value = z * {scale['scale']:.6g} + {scale['mean']:.6g}: ")
        return (f"These telemetry channels were sampled every {row['cadence_s']} seconds.", captions,
                row["question"], row["answer"]+self.eos)

    def length(self, row, stats):
        pre, captions, post, target = self.text(row, stats)
        count = len(captions)
        patches = math.ceil(row["window_length"]/self.patch)
        require(patches <= self.max_patches, "Encoder patch limit exceeded")
        prompt = sum(self.tokens(text) for text in (pre, *captions, post)) + patches * count
        total = prompt + self.tokens(target)
        require(total <= self.limit and prompt + 384 <= self.limit, "Model context limit exceeded")
        return prompt, total

    def batch_check(self, row, stats):
        pre, captions, question, target = self.text(row, stats)
        result = batch(row, stats, self.eos)[0]
        require(set(result) == {"pre_prompt", "time_series_text", "post_prompt", "answer", "time_series"}
                and (result["pre_prompt"], result["time_series_text"], result["post_prompt"], result["answer"])
                == (pre, captions, question, target), "CPU batch text/target mismatch")
        expected = torch.tensor([ch["z"] for ch in row["channels"].values()], dtype=torch.float32)
        require(result["time_series"].device.type == "cpu", "Expected CPU tensor")
        torch.testing.assert_close(result["time_series"], expected, rtol=0, atol=0)
        prediction = batch(row, stats)[0]
        require("answer" not in prediction and set(prediction) == set(result)-{"answer"}, "Inference target leaked")


def waveform_order(row):
    features = FEATURE_SETS[row["feature_count"]]
    task = row["task"]
    if task == "Q3":
        peers = sorted(row["peers"])
        require(len(peers) == 2 and tuple(row["metrics"]) == features, "Q3 peer metrics")
        names = [row["peers"][gpu][metric] for metric in features for gpu in peers]
        require(names == [f"{gpu}_{m}" for m in features for gpu in peers], "Q3 device mapping")
    else:
        names = row["feature_ids"].copy()
        primary = names[0].split("_", 1)[0]
        require(names == [f"{primary}_{metric}" for metric in features], "Primary feature assignment")
        if task == "Q6":
            info = row["q6_waveform_inputs"]
            peers = info["peers"]
            require(info["primary"] == primary and
                    (not peers or (len(peers) == 2 and peers[0] == primary and peers[0] < peers[1])),
                    "Q6 peer assignment")
            names += [f"{gpu}_gpu_util" for gpu in peers if gpu != primary]
    require(list(row["channels"]) == names, "Channel order or channel count mismatch")
    return names


def check_row(row, stats):
    names = waveform_order(row)
    width = row["window_length"]
    require(width in (64, 128, 256) and row["cadence_s"] == 0.1, "Invalid width or cadence")
    hashes = []
    for name in names:
        ch = row["channels"][name]
        metric = name.split("_",1)[1]
        key = row["source"] + "/" + metric
        require(ch["metric"] == metric and ch["unit"] == METRICS[metric][1] and ch["scaler_key"] == key,
                "Units, metric or scaler key mismatch")
        sample, normalized = np.asarray(ch["raw"], dtype=np.float64), np.asarray(ch["z"], dtype=np.float64)
        require(sample.shape == normalized.shape == (width,) and np.isfinite(sample).all()
                and np.isfinite(normalized).all(), "Invalid waveform or array length")
        scale = stats[key]
        require(np.array_equal(normalized, (sample-scale["mean"])/scale["scale"]), "Scaler reconstruction")
        hashes.append(wave_digest(ch["raw"]))
    # Regenerate the prompt from task rules, not from arbitrary input prose.
    task = row["task"]
    ref = row["reference"]
    if task == "Q6":
        meta = row["q6_waveform_inputs"]
        rebuilt, findings = q6_reference(row["channels"], meta["primary"], meta["peers"], row["feature_count"])
        require(rebuilt == ref and findings == row["findings"] and operator_text(row, rebuilt) == row["answer"],
                "Q6 claims do not follow from model waveforms")
        require("diagnostic_context" not in row, "Legacy summaries retained")
        for peer in meta["peers"]:
            require(sum(v>0 for v in row["channels"][f"{peer}_gpu_util"]["raw"]) >= width//4,
                    "Q6 peer is inactive")
        question = expected_q6_question(**meta)
    else:
        question = finish(row, ref, row["answer_code"])["question"]
        if task == "Q4":
            anchor = row["anchor_feature"]
            require(anchor in row["channels"] and row["channels"][anchor]["metric"] == "gpu_util", "Missing Q4 anchor waveform")
            rebuilt = q4_reference(row)
            require(rebuilt == ref and operator_text(row, rebuilt) == row["answer"], "Q4 reference/answer disagreement")
            question = Q4_PRE.format(feature=anchor) + ANCHOR.sub("", question)
    require(row["question"] == question, "Unexpected model prompt text")
    return hashes


def records(path):
    with path.open("rb", buffering=1024*1024) as stream:
        yield from stream


def overlap(old, new):
    output = {}
    for a,b in combinations(SPLITS,2):
        before, after = old[a]&old[b], new[a]&new[b]
        output[f"{a}/{b}"] = dict(existing=len(before), after=len(after),
                                 new=len(after-before), removed=len(before-after))
    return output


def bundle(values):
    return hashlib.sha256(b"".join(sorted(values))).digest()


def preflight(data, context):
    report = json.loads((data/"verification.json").read_text())
    require(report["status"] == "passed" and not report["slice"], "Expected the verified full dataset")
    require(context.tokenizer_files == report["context_tokens"]["tokenizer_files"], "Tokenizer or model config differs")
    for name, info in report["files"].items():
        require((data/name).stat().st_size == info["bytes"], f"Size mismatch for {name}")
        if not name in {f"{s}.jsonl" for s in SPLITS}:
            require(hashlib.sha256((data/name).read_bytes()).hexdigest() == info["sha256"], f"Hash mismatch for {name}")
    stats = loads((data/"scaler.json").read_bytes())
    for row_bytes in records(data/"audit.jsonl"):
        row = loads(row_bytes)
        check_row(row, stats)
        context.length(row, stats)
        context.batch_check(row, stats)
    print(f"CPU preflight passed for {report['rows']} verified rows, audit and metadata hashes, and audited prompts.")


def verify(source, data, context):
    manifest = loads((data/"manifest.json").read_bytes())
    conversion = manifest["waveform_conversion"]
    slice_only = conversion["slice"]
    assignments = loads((source/"manifest.json").read_bytes())["group_splits"]
    require(manifest["group_splits"] == assignments, "Group assignments differ")
    require((data/"scaler.json").read_bytes() == (source/"scaler.json").read_bytes(), "Training scaler changed")
    stats = loads((data/"scaler.json").read_bytes())
    counts, max_by_task, max_sequences = Counter(), Counter(), Counter()
    dtype_checks, changed, added, members, ids = Counter(), Counter(), Counter(), defaultdict(set), set()
    recording_sets = defaultdict(set)
    group_sets = defaultdict(set)
    before, after, single_old, single_new = [defaultdict(set) for _ in range(4)]
    source_fingerprints = defaultdict(set)
    audit_candidates = {}
    max_prompt = max_total = max_target = targets_over_384 = 0
    files = {}
    for split in SPLITS:
        old_lines = ((line for key,line in inputs(source, True) if key==split)
                     if slice_only else records(source/f"{split}.jsonl"))
        digest = hashlib.sha256()
        for old_bytes, new_bytes in zip_longest(old_lines, records(data/f"{split}.jsonl")):
            require(old_bytes is not None and new_bytes is not None, f"{split} changed row count")
            digest.update(new_bytes)
            row = loads(new_bytes)
            task, identifier = row["task"], row["id"]
            try:
                require(identifier not in ids, "Duplicate record ID")
                ids.add(identifier)
                require(row["split"] == assignments[row["group"]] == split, "Split mismatch")
                old = loads(old_bytes) if task in ("Q4","Q6") else row
                if task not in ("Q4","Q6"):
                    require(old_bytes == new_bytes, "Unrelated task changed")
                else:
                    allowed = {"question"} if task == "Q4" else {
                        "question", "channels", "diagnostic_context", "q6_waveform_inputs"}
                    require({k:v for k,v in old.items() if k not in allowed}
                            == {k:v for k,v in row.items() if k not in allowed},
                            "Target, reference, or source metadata changed")
                    changed[task] += 1
                hashes = check_row(row, stats)
                if task == "Q6":
                    require(all(row["channels"][key] == c for key,c in old["channels"].items()),
                            "Q6 primary waveforms were changed")
                    added_count = len(hashes) - len(old["channels"])
                    require(added_count == int(bool(row["q6_waveform_inputs"]["peers"])), "Q6 added peer count")
                    added["Q6_peer_waveforms"] += added_count
                original_hashes = hashes[:len(old["channels"])]
                before[split].add(bundle(original_hashes))
                after[split].add(bundle(hashes))
                single_old[split].update(original_hashes)
                single_new[split].update(hashes)
                source_fingerprints[split].add(row["waveform_hash"])
                members[split].add(row["source_member"])
                recording_sets[split].add(row["run"])
                group_sets[split].add(row["group"])
                counts[f"{split}/{task}/{row['feature_count']}"] += 1
                max_by_task[task] = max(max_by_task[task], len(hashes))
                prompt, total = context.length(row, stats)
                max_prompt, max_total = max(max_prompt,prompt), max(max_total,total)
                max_target = max(max_target, total-prompt)
                targets_over_384 += int(total-prompt > 384)
                max_sequences[task] = max(max_sequences[task], total)
                signature = (split,task,row["feature_count"],len(hashes))
                previous = audit_candidates.get(signature)
                if not previous or previous["window_length"] < row["window_length"]:
                    audit_candidates[signature] = row
                dtype_checks["finite_waveforms"] += len(hashes)
                if len(ids) % 25000 == 0:
                    print(f"Verified {len(ids):,} rows so far", flush=True)
            except (ValueError, KeyError, IndexError) as exc:
                raise ValueError(f"{split}/{task}/{identifier}: {exc}") from exc
        path = data/f"{split}.jsonl"
        files[path.name] = dict(bytes=path.stat().st_size, sha256=digest.hexdigest())
        print(f"Verified {split}: {sum(v for k,v in counts.items() if k.startswith(split+'/')):,} rows", flush=True)
    for sets in (members, recording_sets, group_sets):
        require(all(not sets[a]&sets[b] for a,b in combinations(SPLITS,2)), "Recording or group split overlap")
    require(dict(counts) == loads((data/"counts.json").read_bytes()), "Counts file mismatch")
    if not slice_only:
        original_counts = Counter()
        for key, n in loads((source/"counts.json").read_bytes()).items():
            if key.startswith("examples/"):
                original_counts["/".join(key.split("/")[1:4])] += n
        require(counts == original_counts, "Source split/task/feature counts changed")
    require(conversion["q6_verified"] == conversion["indexed"] == changed["Q6"], "Incomplete Q6 archive replay")
    for row in audit_candidates.values():
        context.batch_check(row, stats)
    for path in data.iterdir():
        if path.is_file() and path.name not in files and path.name not in ("verification.json","SHA256SUMS"):
            files[path.name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report = dict(status="passed", slice=slice_only, rows=len(ids), counts=dict(counts),
                  changed_questions=dict(changed), added_waveforms=dict(added),
                  excluded=0, changed_targets=0, changed_references=0,
                  archive_replay=conversion, finite_waveforms=dtype_checks["finite_waveforms"],
                  model_batch_cpu_cases=len(audit_candidates), max_waveforms_by_task=dict(max_by_task),
                  max_waveforms=max(max_by_task.values()), context_tokens=dict(
                      model_limit=context.limit, max_prompt=max_prompt, max_prompt_plus_target=max_total,
                      max_prompt_plus_384_generation=max_prompt+384, max_teacher_forced_target=max_target,
                      targets_over_384_tokens=targets_over_384,
                      max_prompt_plus_target_by_task=dict(max_sequences), patch_size=context.patch,
                      tokenizer_files=context.tokenizer_files),
                  split_integrity=dict(disjoint_ids=True, disjoint_members=True, disjoint_runs=True, disjoint_groups=True),
                  overlap=dict(
                      definition="Distinct exact raw fingerprints, bundle order and names ignored; no fuzzy matching",
                      input_bundles=overlap(before,after), individual_waveforms=overlap(single_old,single_new),
                      source_window_hashes=overlap(source_fingerprints,source_fingerprints)), files=files)
    (data/"verification.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    manifest_hash = hashlib.sha256((data/"verification.json").read_bytes()).hexdigest()
    (data/"SHA256SUMS").write_text("".join(f"{value['sha256']}  {key}\n" for key,value in sorted(files.items()))
                                   + f"{manifest_hash}  verification.json\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("files","counts")}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--base", type=Path, required=True, help="local Llama tokenizer/config; weights are never loaded")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if not args.preflight and not args.source:
        p.error("--source is required for full verification")
    require(not torch.cuda.is_available(), "Set CUDA_VISIBLE_DEVICES='' for CPU verification")
    ctx = Context(args.base)
    if args.preflight:
        preflight(args.data, ctx)
    else:
        verify(args.source, args.data, ctx)


if __name__ == "__main__":
    main()
