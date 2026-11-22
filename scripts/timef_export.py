"""Build a TimeF release and verify read-back of the first window."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from timenet.reader import TimeFReader
from timenet.registry import DatasetVersion
from timef_connector import CONNECTOR

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    p.add_argument("registry", type=Path)
    a = p.parse_args()
    os.environ["GPUDOC_PREPARED"] = str(a.prepared)
    connector = CONNECTOR()
    dataset = connector.convert(connector.download(a.prepared))
    version = dataset.write(path=a.registry)
    with (a.prepared / "train.jsonl").open(encoding="utf-8") as f:
        sample = json.loads(next(f))
    print("TimeF release:", version)
    reader = TimeFReader(DatasetVersion.open_local(version))
    try:
        restored = reader.read()
        for sig in restored.records[0].signals:
            np.testing.assert_allclose(sig.to_numpy(), sample["channels"][sig.name]["raw"], rtol=1e-6)
        assert len(restored.records) == len(dataset.records)
    finally:
        reader.close()
