"""Offline integration checks. All files are generated in a temporary directory."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import model
from score import read, score
from telemetry import event_task, fixture, prepare, read_run, validate


class TinyModel(torch.nn.Module):
    """Exercise the optimizer and checkpoint paths using a local regression problem."""
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(1, 4)
        self.projector = torch.nn.Linear(4, 1)
        self.llm = torch.nn.Linear(1, 1).requires_grad_(False)

    def get_eos_token(self):
        return ""

    def compute_loss(self, row):
        x = torch.tensor([[row["channels"][row["feature"]]["z"][0]]])
        return (self.projector(self.encoder(x)).squeeze() - float(row["answer"] == "up")).square()


def run(root):
    labeled = {"id":"r", "event_labels":{"reviewed":[[0,128]], "positive":[[60,67]], "provenance":"fixture"}}
    assert event_task(labeled, 64, 64)[1]["answer"] == "0 3"
    assert not event_task(labeled, 128, 64)
    item = dict(event_task(labeled, 0, 64)[1], id="x", group="r")
    assert score({"x":item}, {"x":dict(item,prediction="60 62")})["mean_interval_iou"] == .5
    fixture(root / "source")
    spec = root / "source/manifest.json"
    manifest = json.loads(spec.read_text())
    prepare(spec, root / "data", 64)
    data = root / "data"
    stats = json.loads((data / "scaler.json").read_text())
    assert stats["fixture/gpu_util"]["count"] == 12 * 128
    refs = read(data / "validation.jsonl")
    assert len(refs) == 12
    with (data / "validation.jsonl").open(encoding="utf-8") as stream:
        raw_rows = [json.loads(line) for line in stream]
    for row in raw_rows:
        for name, channel in row["channels"].items():
            s = stats["fixture/" + name]
            np.testing.assert_allclose(np.asarray(channel["z"]) * s["scale"] + s["mean"], channel["raw"])
    altered = pd.read_csv(root / "source/run-17.csv")
    altered["busy_fraction"] = 999
    altered["board_W"] = np.nan
    altered.to_csv(root / "source/run-17.csv", index=False)
    prepare(spec, root / "alt", 64)
    assert (root / "alt/scaler.json").read_bytes() == (data / "scaler.json").read_bytes()
    with (root / "alt/test.jsonl").open(encoding="utf-8") as stream:
        affected = [r for line in stream if (r := json.loads(line))["run"] == "fixture-17"]
    assert affected and all("gpu_power" not in r["channels"] for r in affected)
    manifest["runs"][-1]["group"] = manifest["runs"][0]["group"]
    try:
        validate(manifest, spec.parent)
    except ValueError as exc:
        assert "partition" in str(exc)
    else:
        raise AssertionError("Leaking run accepted")

    long = pd.DataFrame({"ts": [0,0,1000,1000], "key": ["u","p"]*2, "val": [.4,100,.5,120]})
    long.to_parquet(root / "long.parquet")
    t, v = read_run(root, {"id":"x", "source":"reveal","file":"long.parquet"},
                    {"time":"ts","time_unit":"ms","long":{"metric":"key","value":"val"},
                     "features":{"gpu_util":{"column":"u","factor":100},"gpu_power":{"column":"p"}}})
    np.testing.assert_equal(t, [0, 1])
    np.testing.assert_equal(v["gpu_util"], [40, 50])
    preds = {k: dict(r, prediction=r["answer"]) for k,r in refs.items()}
    assert score(refs, preds)["trend_exact_accuracy"] == 1
    preds[next(iter(preds))]["prediction"] = "unparseable"
    assert score(refs, preds)["trend_exact_accuracy"] < 1

    net = TinyModel()
    args = Namespace(data=data, out=root / "models", epochs=1, limit=6, val_limit=2,
                     seed=17, lr=.01, accum=4, resume=False)
    identity = {"base": "local-test"}
    frozen = net.llm.weight.detach().clone()
    original = net.encoder.weight.detach().clone()
    with patch.object(model, "batch", side_effect=lambda row, stats, eos=None: row):
        model.train(args, net, stats, identity)
        clone = TinyModel()
        model.restore(clone, args.out / "latest.pt", identity)
        torch.testing.assert_close(clone.encoder.weight, net.encoder.weight)
        assert not torch.equal(original, net.encoder.weight)
        torch.testing.assert_close(frozen, net.llm.weight)
        args.resume, args.epochs = True, 2
        model.train(args, clone, stats, identity)
        assert model.restore(net, args.out / "latest.pt", identity)["epoch"] == 2


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
    print("Offline checks passed.")
