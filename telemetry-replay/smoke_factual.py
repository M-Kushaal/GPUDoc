import csv
import json
import sys
from urllib.request import Request, urlopen
from pathlib import Path

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
file = Path(__file__).resolve().parent / "dist/dr-gpu-selected-window-60s-slow-replay.csv"
with file.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
rows = rows[-256:]
features = [{"name": name, "values": [float(row[name]) for row in rows]}
            for name in rows[0] if name != "time_s"]
question = "What changed in GPU utilization, power and temperature in this window, and by how much?"
request = Request(f"http://127.0.0.1:{port}/infer",
                  data=json.dumps(dict(question=question, features=features)).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=180) as response:
    answer = json.load(response)
assert answer["model"] == "factual-lora" and answer["answer"].strip(), answer
print(json.dumps(answer, indent=2))
