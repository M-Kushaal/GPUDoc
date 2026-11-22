"""streamlit run scripts/app.py -- path/to/validation.jsonl [predictions.jsonl]"""
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Dr. GPU", layout="wide")
st.title("Dr. GPU")
if len(sys.argv) < 2:
    st.info("Pass a prepared split after -- on the command line.")
    st.stop()


@st.cache_data
def read_rows(path, modified):
    with open(path, encoding="utf-8") as f:
        return {row["id"]: row for line in f if (row := json.loads(line))}


def load(path):
    return read_rows(path, Path(path).stat().st_mtime_ns)


rows = load(sys.argv[1])
key = st.selectbox("Recording / window / question", list(rows))
row = rows[key]
st.caption(f"{row['source']} · start {row['start_s']:g} s · sample interval {row['cadence_s']:g} s")
st.write(row["question"])
if len(sys.argv) > 2:
    pred = load(sys.argv[2]).get(key)
    st.write("Saved model answer", pred["prediction"] if pred else "No prediction for this window")
for name, channel in row["channels"].items():
    values = channel["raw"]
    frame = pd.DataFrame({"seconds": [row["start_s"] + i * row["cadence_s"] for i in range(len(values))],
                          name: values}).set_index("seconds")
    st.line_chart(frame, y_label=f"{name} ({channel['unit']})")
with st.expander("Reference and evidence"):
    st.write(row["answer"], row["provenance"])
    if "delta" in row:
        st.write(f"Second-half minus first-half median: {row['delta']:.3g} {row['channels'][row['feature']]['unit']}")

if os.environ.get("GPUDOC_LIVE") == "1":
    import torch
    from model import batch, digest, get_model, precision, restore

    @st.cache_resource
    def load_live(base, temporal, scaler_path, checkpoint, scaler_hash):
        args = Namespace(base=Path(base), temporal=Path(temporal))
        model = get_model(args)
        if checkpoint:
            identity = dict(base=str(args.base.resolve()), temporal=digest(args.temporal), scaler=scaler_hash)
            restore(model, Path(checkpoint), identity)
        return model, json.loads(Path(scaler_path).read_text())

    question = st.text_input("Ask about this window", value=row["question"], key=key)
    if st.button("Run live inference") and question.strip():
        scaler = Path(sys.argv[1]).with_name("scaler.json")
        with st.spinner("Reading the trace"):
            net, stats = load_live(os.environ["BASE"], os.environ["TS"], str(scaler),
                                   os.environ.get("GPUDOC_CHECKPOINT"), digest(scaler))
            with torch.inference_mode(), precision(net):
                answer = net.generate(batch(dict(row, question=question), stats),
                                      max_new_tokens=96, do_sample=False)[0]
        st.write("Live model answer", answer)
