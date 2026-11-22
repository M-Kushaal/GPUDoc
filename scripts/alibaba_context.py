"""Summarize the official headerless pai_sensor_table.csv one chunk at a time."""
import argparse
from pathlib import Path
import pandas as pd

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("header", type=Path, help="Official pai_sensor_table.header")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    names = args.header.read_text().strip().replace("\n", ",").split(",")
    cols = ["worker_name", "machine", "gpu_name", "gpu_wrk_util", "avg_gpu_wrk_mem"]
    if not set(cols).issubset(names):
        raise ValueError(f"Expected official sensor header, got {names}")
    with args.out.open("x", encoding="utf-8", newline="") as f:
        for i, chunk in enumerate(pd.read_csv(args.csv, names=names, header=None, usecols=cols,
                                              chunksize=50000)):
            chunk.rename(columns={"gpu_wrk_util": "instance_mean_gpu_util_pct",
                                  "avg_gpu_wrk_mem": "instance_mean_gpu_mem_GB"}).to_csv(
                                      f, index=False, header=i == 0)
