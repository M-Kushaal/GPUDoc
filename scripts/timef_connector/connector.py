"""Local build from prepared JSONL. Set GPUDOC_PREPARED to the versioned dataset directory."""
import json
import os
from pathlib import Path

import numpy as np
from timenet.connectors import BaseConnector
from timenet.dataset import Record, Source, Signal, TimeFDataset
from timenet.dataset.axis import RegularAxis
from timenet.types import TimeSeriesSpec, AnswerTask
from timenet.types.splits import Split


class WindowConnector(BaseConnector[Path]):
    def download(self, cache_dir):
        root = Path(os.environ["GPUDOC_PREPARED"])
        return [root / f"{split}.jsonl" for split in ("train", "validation", "test")]

    def convert(self, raw_refs):
        card = self.metadata()
        dataset = TimeFDataset(metadata=card)
        for path in raw_refs:
            previous = None
            with path.open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    if card.dataset_id == "gpudoc/telemetry-fixture" and row["source"] != "fixture":
                        raise ValueError("Supply a source-specific dataset card for real recordings.")
                    key = (row["run"], row["start_s"])
                    if key != previous:
                        axis = RegularAxis.from_rate_hz(1 / row["cadence_s"])
                        signals = []
                        for name, ch in row["channels"].items():
                            unit = {"samples/s": "1/second", "%": "percent"}.get(ch["unit"], ch["unit"])
                            spec = TimeSeriesSpec(spec_type=name, name=name, unit_value=unit, dtype="float32")
                            signals.append(Signal(name=name, time_axis=axis, spec=spec,
                                                  data=np.asarray(ch["raw"], dtype="float32")))
                        record = Record(sources=(Source(name="telemetry", signals=tuple(signals)),),
                                        metadata={k: row[k] for k in ("run", "source", "group", "start_s")})
                        dataset.add_record(record=record)
                        previous = key
                    dataset.add_task(task=AnswerTask(inputs=(record,), prompt=row["question"],
                                                     targets=(row["answer"],), split=Split(path.stem)))
        return dataset
