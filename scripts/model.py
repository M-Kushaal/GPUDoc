"""Single-H100 OpenTSLM-SP inference and encoder/projector SFT."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from reveal_factual import continuation_loss, epoch_order


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Examples:
    """Index JSONL by byte offset so raw waveforms stay on disk."""
    def __init__(self, path, limit=None):
        self.path = path
        self.offsets = []
        self.stream = None
        with path.open("rb") as f:
            while limit is None or len(self.offsets) < limit:
                pos = f.tell()
                if not f.readline():
                    break
                self.offsets.append(pos)
        if not self.offsets:
            raise ValueError(f"No examples in {path}")

    def __len__(self):
        return len(self.offsets)

    def __enter__(self):
        self.stream = self.path.open("rb")
        return self

    def __exit__(self, *exc):
        self.stream.close()
        self.stream = None

    def __getitem__(self, index):
        if self.stream is not None:
            self.stream.seek(self.offsets[index])
            return json.loads(self.stream.readline())
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())


def batch(row, stats, eos=None):
    from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
    names, series = [], []
    for name, c in row["channels"].items():
        s = stats[c.get("scaler_key", row["source"] + "/" + name)]
        names.append(f"{name} ({c['unit']}); physical value = z * {s['scale']:.6g} + {s['mean']:.6g}: ")
        series.append(c["z"])
    sample = {"pre_prompt": f"These telemetry channels were sampled every {row['cadence_s']} seconds.",
              "time_series_text": names, "time_series": series, "post_prompt": row["question"]}
    if eos is not None:
        sample["answer"] = row["answer"] + eos
    return extend_time_series_to_match_patch_size_and_aggregate([sample], normalize=False)


def get_model(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA runtime is required. Check nvidia-smi and the PyTorch CUDA wheel.")
    if not args.base.is_dir() or not args.temporal.is_file():
        raise ValueError("Pass a local Llama-3.2-1B snapshot and the TSQA-SP model_checkpoint.pt.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP
    model = OpenTSLMSP(llm_id=str(args.base.resolve()), device="cuda")
    model.load_from_file(str(args.temporal))
    model.requires_grad_(False)
    model.eval()
    return model


def save_state(out, state):
    with NamedTemporaryFile(dir=out.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def adapter_state(model):
    cfg = getattr(model, '_reveal_lora', None)
    if cfg is None:
        return dict(lora_config=None, lora_state=None)
    from peft import get_peft_model_state_dict
    return dict(lora_config=cfg, lora_state=get_peft_model_state_dict(model.llm))


def enable_adapter(model, cfg):
    from peft import LoraConfig, get_peft_model, TaskType
    if getattr(model, '_reveal_lora', None) is not None:
        if model._reveal_lora != cfg:
            raise ValueError('LoRA configuration differs')
        return
    model.llm = get_peft_model(model.llm, LoraConfig(task_type=TaskType.CAUSAL_LM,
        r=cfg['r'], lora_alpha=cfg['alpha'], lora_dropout=cfg['dropout'],
        target_modules=['q_proj', 'v_proj'], bias='none'))
    model._reveal_lora = cfg


# Hashes from the exact Llama snapshot used during training.
_REVEAL_BASE_FILES = {
    "config.json": "bfb5d39c327ee5c3a65e3574596ff30b052a445cfc59a25bdf3b4c0c5a44f4d2",
    "model.safetensors": "68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a",
    "tokenizer.json": "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4",
    "tokenizer_config.json": "8004530facf809ac432114de2a4dcc65fcb632da5ec16d666091aeb6a2ee444a",
    "generation_config.json": "da81b0dd4001a8e19fb5840d2b524f6957f44ddde6f5c3fe32b1f36cef5205bf",
    "special_tokens_map.json": "cc2e013b7545f183ef03e079a3c91c6f364fa37e4068c512d7dd843e59024535",
}


def inference_identity(base, temporal, scaler, checkpoint=None):
    base = base.resolve()
    identity = dict(base=str(base), temporal=digest(temporal), scaler=digest(scaler))
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)["identity"]
        if saved["base"] == "/mnt/shared/models/llama-3.2-1b" and saved["base"] != identity["base"]:
            for name, expected in _REVEAL_BASE_FILES.items():
                file = base / name
                if not file.is_file() or digest(file) != expected:
                    raise ValueError(f"Relocated Llama snapshot failed verification: {name}")
            identity["base"] = saved["base"]
    return identity


def restore(model, path, identity):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != identity:
        raise ValueError("Base model, temporal weights or scaler differ from checkpoint.")
    cfg = saved.get('lora_config')
    if cfg is not None:
        enable_adapter(model, cfg)
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        expected = get_peft_model_state_dict(model.llm)
        if set(expected) != set(saved['lora_state']):
            raise ValueError('Missing/unexpected adapter checkpoint keys')
        set_peft_model_state_dict(model.llm, saved['lora_state'])
    elif getattr(model, '_reveal_lora', None) is not None:
        raise ValueError('Cannot resume adapter run from a frozen-backbone checkpoint')
    model.encoder.load_state_dict(saved["encoder"])
    model.projector.load_state_dict(saved["projector"])
    return saved


def warm_start(model, path, identity, require_lora=True):
    """Restore learned modules only; caller creates a fresh optimizer/run."""
    saved = restore(model, path, identity)
    if require_lora and not saved.get('lora_config'):
        raise ValueError('Warm-start candidate must contain trained LoRA tensors')
    return dict(initial_checkpoint_sha256=digest(path),
                initialization='encoder+projector+LoRA only; fresh optimizer/epoch/best',
                initial_epoch=0, initial_best=None,
                lora_config=saved.get('lora_config'))


def precision(model):
    return torch.autocast("cuda", dtype=torch.bfloat16) if next(model.parameters()).is_cuda else nullcontext()


def train(args, model, stats, identity):
    with (Examples(args.data / "train.jsonl", args.limit) as trainset,
          Examples(args.data / "validation.jsonl", args.val_limit) as valset):
        if args.validation_selection:
            selection = json.loads(args.validation_selection.read_text())
            if selection['source_sha256'] != digest(valset.path):
                raise ValueError('Validation selection source changed')
            if args.val_limit:
                raise ValueError('Do not combine --val-limit with validation selection')
            selected = selection['rows']
            for item in selected:
                if valset[item['index']]['id'] != item['id']:
                    raise ValueError('Validation selection ID mismatch')
            valset.offsets = [valset.offsets[item['index']] for item in selected]
        train_epochs(args, model, stats, identity, trainset, valset)


def train_epochs(args, model, stats, identity, trainset, valset):
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"
    best_path = args.out / "best.pt"
    if not args.resume and (latest.exists() or best_path.exists()):
        raise ValueError("Use a new output directory or --resume.")
    initial_sha = None
    if args.init_checkpoint:
        if args.resume:
            raise ValueError('--init-checkpoint is a fresh run, not --resume')
        receipt = warm_start(model, args.init_checkpoint, identity, require_lora=args.lora)
        initial_sha = receipt['initial_checkpoint_sha256']
        print(json.dumps(receipt), flush=True)
    elif args.resume:
        initial_sha = torch.load(latest, map_location='cpu', weights_only=True).get('config', {}).get('initial_checkpoint_sha256')
    weights = None
    if args.sampling_metadata:
        if args.limit:
            raise ValueError('Sampling metadata requires the full train index; use --epoch-samples')
        plan = json.loads(args.sampling_metadata.read_text())
        if plan['source_sha256'] != digest(trainset.path) or plan['rows'] != len(trainset):
            raise ValueError('Sampling source mismatch')
        weights = plan['weights']
        if len(weights) != len(trainset) or any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError('Invalid sampling weights')
    annotations = None
    if args.annotations:
        from reveal_factual import answer_hash
        annotations = {}
        with args.annotations.open() as f:
            for line in f:
                entry = json.loads(line)
                if entry['id'] in annotations:
                    raise ValueError('Duplicate annotation ID')
                annotations[entry['id']] = entry
    if args.lora:
        enable_adapter(model, dict(r=args.lora_rank, alpha=2*args.lora_rank, dropout=0.05))
    epoch_size = args.epoch_samples or len(trainset)
    cfg = dict(train=digest(trainset.path), validation=digest(valset.path), seed=args.seed,
               lr=args.lr, accum=args.accum, limit=args.limit, val_limit=args.val_limit)
    if args.loss_mode != 'legacy' or args.lora or args.sampling_metadata or args.validation_selection or args.epoch_samples:
        cfg.update(loss_mode=args.loss_mode, factual_weight=args.factual_weight,
               lora=getattr(model, '_reveal_lora', None), epoch_samples=epoch_size,
               sampling=digest(args.sampling_metadata) if args.sampling_metadata else None,
               annotations=digest(args.annotations) if args.annotations else None,
               validation_selection=digest(args.validation_selection) if args.validation_selection else None)
    if initial_sha is not None:
        cfg['initial_checkpoint_sha256'] = initial_sha
    # Teacher-forced loss does not reuse an autoregressive KV cache.
    if hasattr(getattr(model, "llm", None), "config"):
        model.llm.config.use_cache = False
    model.encoder.requires_grad_(True)
    model.projector.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    start_epoch, best = 0, math.inf
    completed_before, loss_before, rng_state = 0, 0., None
    if args.resume:
        ck = restore(model, latest, identity)
        if ck["config"] != cfg:
            raise ValueError("Training data or hyperparameters changed on resume")
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch, best = ck["epoch"], ck["best"]
        completed_before = ck.get("completed", 0)
        loss_before = ck.get("loss_sum", 0.)
        rng_state = ck.get("rng")
        if not 0 <= completed_before <= epoch_size:
            raise ValueError("Invalid checkpoint training position")
        if completed_before != epoch_size and completed_before % args.accum:
            raise ValueError("Checkpoint position is inside an optimizer step")
        del ck
    def checkpoint(epoch, completed, loss_sum):
        save_state(latest, dict(
            identity=identity, encoder=model.encoder.state_dict(),
            projector=model.projector.state_dict(), optimizer=optimizer.state_dict(),
            config=cfg, best=best, epoch=epoch, completed=completed,
            loss_sum=loss_sum, **adapter_state(model), rng=dict(cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])))
        print(json.dumps(dict(checkpoint=str(latest), epoch=epoch + 1,
                              completed=completed)), flush=True)

    eos = model.get_eos_token()
    for epoch in range(start_epoch, args.epochs):
        torch.manual_seed(args.seed + epoch)
        order = list(range(len(trainset)))
        if weights is not None:
            order = random.Random(args.seed + epoch).choices(range(len(trainset)), weights=weights, k=epoch_size)
        else:
            random.Random(args.seed + epoch).shuffle(order)
            order = order[:epoch_size]
        model.encoder.train()
        model.projector.train()
        if getattr(model, '_reveal_lora', None):
            model.llm.train()
        token_metrics = dict(factual_loss_sum=0., factual_tokens=0, prose_loss_sum=0., prose_tokens=0)
        device = params[0].device
        running = torch.tensor(loss_before, device=device)
        if rng_state is not None:
            torch.set_rng_state(rng_state["cpu"])
            if rng_state["cuda"]:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        if not args.resume and epoch == 0:
            checkpoint(epoch, 0, 0.)
        resumed_at = completed_before
        train_started = perf_counter()
        for begin in range(completed_before, len(order), args.accum):
            indices = order[begin:begin + args.accum]
            optimizer.zero_grad(set_to_none=True)
            batch_loss = torch.zeros((), device=device)
            for idx in indices:
                with precision(model):
                    row = trainset[idx]
                    if args.loss_mode == 'legacy':
                        loss = model.compute_loss(batch(row, stats, eos))
                    else:
                        ann = annotations[row['id']] if annotations is not None else None
                        loss, metrics = continuation_loss(model, batch(row, stats), row, args.factual_weight, ann)
                        for key, value in metrics.items():
                            token_metrics[key] += value
                (loss / len(indices)).backward()
                batch_loss += loss.detach()
            if not torch.isfinite(batch_loss):
                raise ValueError(f"Nonfinite loss in examples {indices}")
            running += batch_loss
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if begin == 0 and norm.item() == 0:
                raise RuntimeError("Zero training gradient")
            optimizer.step()
            completed = begin + len(indices)
            if (begin // args.accum + 1) % args.save_every == 0 or completed == len(order):
                checkpoint(epoch, completed, running.item())
            if (begin // args.accum + 1) % 250 == 0:
                print(json.dumps(dict(epoch=epoch + 1, completed=completed, total=len(order),
                                      train_examples_per_s=(completed - resumed_at) / (perf_counter() - train_started))),
                      flush=True)
        completed_before, loss_before, rng_state = 0, 0., None
        train_loss = running.item() / len(order)
        train_s = perf_counter() - train_started
        model.eval()
        validation_started = perf_counter()
        with torch.inference_mode(), precision(model):
            total = torch.zeros((), device=device)
            for i in range(len(valset)):
                row = valset[i]
                if args.loss_mode == 'legacy':
                    total += model.compute_loss(batch(row, stats, eos))
                else:
                    # Checkpoint selection always uses ordinary continuation CE.
                    value, _ = continuation_loss(model, batch(row, stats), row, 1.)
                    total += value
            score = total.item() / len(valset)
        validation_s = perf_counter() - validation_started
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite validation loss")
        state = dict(identity=identity, encoder=model.encoder.state_dict(),
                     projector=model.projector.state_dict(), epoch=epoch + 1, **adapter_state(model))
        if score < best:
            best = score
            save_state(best_path, state)
        save_state(latest, dict(state, optimizer=optimizer.state_dict(), config=cfg, best=best))
        print(json.dumps(dict(epoch=epoch + 1, train_loss=train_loss, validation_loss=score,
                              factual_ce=token_metrics['factual_loss_sum']/max(1,token_metrics['factual_tokens']),
                              prose_ce=token_metrics['prose_loss_sum']/max(1,token_metrics['prose_tokens']),
                              token_metrics_scope='examples processed in this invocation; legacy mode has no token metrics',
                              **token_metrics,
                              train_seconds=train_s, validation_seconds=validation_s,
                              train_examples_per_s=(len(order) - resumed_at) / train_s,
                              validation_examples_per_s=len(valset) / validation_s,
                              peak_GiB=torch.cuda.max_memory_allocated()/2**30 if device.type == "cuda" else 0.)), flush=True)


def predict(args, model, stats, identity):
    if args.checkpoint:
        restore(model, args.checkpoint, identity)
    model.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (Examples(args.data / (args.split + ".jsonl"), args.limit) as examples,
          args.out.open("x", encoding="utf-8") as f, torch.inference_mode(), precision(model)):
        for i in range(len(examples)):
            row = examples[i]
            answer = model.generate(batch(row, stats), max_new_tokens=args.tokens, do_sample=False)[0]
            payload = {k: row[k] for k in ("id", "group", "source", "task", "question", "answer", "provenance")}
            f.write(json.dumps(dict(payload, prediction=answer)) + "\n")
            if (i + 1) % 250 == 0:
                f.flush()
                print(f"Generated {i + 1}/{len(examples)} answers", flush=True)
            if i == 0:
                print(row["question"], answer, sep="\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("smoke", "infer", "train"):
        sub = subs.add_parser(cmd)
        paths = ("base", "temporal") if cmd == "smoke" else ("base", "temporal", "data", "out")
        for name in paths:
            sub.add_argument("--" + name, required=True, type=Path)
        if cmd == "smoke":
            continue
        sub.add_argument("--limit", type=int)
        if cmd == "infer":
            sub.add_argument("--split", choices=["train", "validation", "test"], default="validation")
            sub.add_argument("--checkpoint", type=Path)
            sub.add_argument("--tokens", type=int, default=64)
        else:
            sub.add_argument("--epochs", type=int, default=2)
            sub.add_argument("--lr", type=float, default=1e-5)
            sub.add_argument("--seed", type=int, default=17)
            sub.add_argument("--accum", type=int, default=8)
            sub.add_argument("--val-limit", type=int)
            sub.add_argument('--init-checkpoint', type=Path, help='Warm-start learned modules; fresh optimizer and epoch counter')
            sub.add_argument('--sampling-metadata', type=Path)
            sub.add_argument('--annotations', type=Path)
            sub.add_argument('--validation-selection', type=Path)
            sub.add_argument('--epoch-samples', type=int)
            sub.add_argument('--loss-mode', choices=['legacy', 'continuation'], default='legacy')
            sub.add_argument('--factual-weight', type=float, default=1.)
            sub.add_argument('--lora', action='store_true')
            sub.add_argument('--lora-rank', type=int, default=8)
            sub.add_argument("--resume", action="store_true")
            sub.add_argument("--save-every", type=int, default=250,
                             help="Save latest.pt every N optimizer steps")
    args = p.parse_args()
    for name in ("limit", "epochs", "accum", "tokens", "val_limit", "lr", "save_every", "epoch_samples", "factual_weight", "lora_rank"):
        value = getattr(args, name, None)
        if value is not None and (not math.isfinite(value) or value <= 0):
            p.error(f"{name} must be positive")
    if args.cmd == 'train':
        if args.init_checkpoint and args.resume:
            p.error('--init-checkpoint and --resume are mutually exclusive')
        if args.loss_mode == 'legacy' and (args.annotations or args.factual_weight != 1.):
            p.error('Factual weighting/annotations require --loss-mode continuation')
        if args.epoch_samples and not args.sampling_metadata:
            p.error('--epoch-samples requires --sampling-metadata')
    torch.manual_seed(getattr(args, 'seed', 17))
    model = get_model(args)
    if args.cmd == "smoke":
        row = dict(source="demo", cadence_s=1, question="Does GPU utilization rise or fall?",
                   channels={"gpu_util": dict(unit="%", z=[1.] * 32 + [-1.] * 32)})
        with torch.inference_mode(), precision(model):
            result = model.generate(batch(row, {"demo/gpu_util": {"mean": 60, "scale": 20}}),
                                    max_new_tokens=32, do_sample=False)
        print("Synthetic trace: 80% for 32 seconds, then 40% for 32 seconds.")
        print("Pretrained answer:", result[0])
        return
    scaler = args.data / "scaler.json"
    stats = json.loads(scaler.read_text())
    identity = inference_identity(args.base, args.temporal, scaler, args.checkpoint if args.cmd == "infer" else None)
    (train if args.cmd == "train" else predict)(args, model, stats, identity)


if __name__ == "__main__":
    main()
