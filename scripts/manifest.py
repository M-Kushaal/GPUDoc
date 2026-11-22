"""Join audited source schemas with a run inventory, splitting whole groups reproducibly."""
import argparse
import csv
import json
import os
import random
from pathlib import Path
from telemetry import validate, write_json


def build(schemas, inventory, out, seed):
    with inventory.open(encoding="utf-8-sig", newline="") as f:
        runs = list(csv.DictReader(f))
    groups = sorted({r["group"].strip() for r in runs})
    if "" in groups or len(groups) < 3:
        raise ValueError("Supply at least three named independent recording groups.")
    random.Random(seed).shuffle(groups)
    size = max(1, round(len(groups)*.15))
    assigned = {g: "test" if i < size else "validation" if i < 2*size else "train"
                for i,g in enumerate(groups)}
    explicit = [bool(r.get("split", "").strip()) for r in runs]
    if any(explicit) and not all(explicit):
        raise ValueError("Specify splits for all rows, or let the builder assign all groups.")
    result = dict(schemas=json.loads(schemas.read_text(encoding="utf-8-sig")), runs=[])
    for raw in runs:
        r = {k: raw[k].strip() for k in ("id","group","source","file")}
        r["split"] = raw["split"].strip() if all(explicit) else assigned[r["group"]]
        if r["source"] not in result["schemas"]:
            raise ValueError(f"Missing schema for {r['source']}")
        path = (inventory.parent / r["file"]).resolve(strict=True)
        r["file"] = os.path.relpath(path, out.parent)
        if raw.get("where"):
            r["where"] = json.loads(raw["where"])
        result["runs"].append(r)
    validate(result, out.parent)
    if out.exists():
        raise FileExistsError(out)
    write_json(out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("schemas","inventory","out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    build(a.schemas, a.inventory, a.out, a.seed)
