"""Serve the factual-LoRA checkpoint with its evaluated preprocessing."""
import argparse
import json
from pathlib import Path
import re
import sys


REVEAL_METRICS = {
    "utilization.gpu": "gpu_util",
    "power.draw": "gpu_power",
    "temperature.gpu": "gpu_temp",
    "clocks.current.sm": "gpu_clock",
    "clocks.current.graphics": "gpu_graphics_clock",
    "clocks.current.memory": "gpu_mem_clock",
    "temperature.memory": "gpu_mem_temp",
    "memory.used": "gpu_mem_used",
    "utilization.memory": "gpu_mem_util",
}


class FactualInference:
    def __init__(self, scripts, base, temporal, scaler, checkpoint):
        sys.path.insert(0, str(Path(scripts).resolve()))
        import model as pipeline

        paths = argparse.Namespace(base=Path(base), temporal=Path(temporal))
        scaler = Path(scaler)
        self.pipeline = pipeline
        self.stats = json.loads(scaler.read_text(encoding="utf-8"))
        identity = pipeline.inference_identity(paths.base, paths.temporal, scaler, Path(checkpoint))
        self.model = pipeline.get_model(paths)
        saved = pipeline.restore(self.model, Path(checkpoint), identity)
        if not saved.get("lora_config"):
            raise RuntimeError("Checkpoint does not contain trained LoRA weights.")
        self.model.requires_grad_(False)
        self.model.eval()

    def answer(self, question, features):
        channels = {}
        for feature in features:
            name = feature["name"]
            canonical = re.fullmatch(r"(gpu\d+_(gpu_\w+))\s*\[([^]]+)\]", name)
            reveal = re.fullmatch(r"GPU:\s*(.+)\.(\d+)\.htc-[^.\[]+\[([^]]+)\]", name)
            if canonical:
                channel_id, metric, unit = canonical.groups()
            elif reveal and reveal[1] in REVEAL_METRICS:
                metric = REVEAL_METRICS[reveal[1]]
                channel_id, unit = f"gpu{reveal[2]}_{metric}", reveal[3]
            else:
                continue
            key = f"reveal/{metric}"
            values = feature["values"]
            if key not in self.stats or any(value is None for value in values):
                continue
            expected_unit = {"gpu_util": "%", "gpu_power": "W", "gpu_temp": "degC",
                             "gpu_clock": "MHz", "gpu_graphics_clock": "MHz",
                             "gpu_mem_clock": "MHz", "gpu_mem_temp": "degC",
                             "gpu_mem_used": "MiB", "gpu_mem_util": "%"}[metric]
            if unit not in ({"C", "degC", "°C"} if expected_unit == "degC" else {expected_unit}):
                continue
            scale = self.stats[key]
            channels[channel_id] = dict(
                unit=expected_unit, scaler_key=key,
                z=[(value - scale["mean"]) / scale["scale"] for value in values],
            )
        if not channels:
            raise ValueError("Select a complete, supported Reveal GPU signal for this window.")
        row = dict(source="reveal", cadence_s=0.1, question=question, channels=channels)
        return self.answer_row(row)

    def answer_row(self, row):
        with self.pipeline.precision(self.model):
            return self.model.generate(self.pipeline.batch(row, self.stats),
                                       max_new_tokens=512, do_sample=False)[0].strip()
