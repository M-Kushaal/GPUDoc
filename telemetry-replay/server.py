"""Serve Dr. GPU and OpenTSLM inference on the same loopback address."""
import os
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, request

app = Flask(__name__, static_folder=str(Path(__file__).resolve().parent / "dist"), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
model = None
lock = Lock()

def load_model(torch, model_class):
    base = os.getenv("DR_GPU_BASE")
    checkpoint = os.getenv("DR_GPU_TEMPORAL")
    if base or checkpoint:
        if not base or not checkpoint or not Path(base).is_dir() or not Path(checkpoint).is_file():
            raise RuntimeError("Set DR_GPU_BASE to the local Llama snapshot and DR_GPU_TEMPORAL to its OpenTSLM checkpoint file.")
        if not torch.cuda.is_available():
            raise RuntimeError("The local H100 model requires CUDA. Check nvidia-smi and the active PyTorch environment.")
        base = str(Path(base).resolve())
        checkpoint = str(Path(checkpoint).resolve())
        device = "cuda"
    else:
        from huggingface_hub import hf_hub_download
        base = "meta-llama/Llama-3.2-1B"
        checkpoint = hf_hub_download("OpenTSLM/llama-3.2-1b-tsqa-sp", "model_checkpoint.pt", token=os.getenv("HF_TOKEN"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
    candidate = model_class(llm_id=base, device=device)
    candidate.load_from_file(checkpoint)
    candidate.eval()
    app.logger.info("OpenTSLM loaded on %s", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")
    return candidate


@app.get("/")
def home():
    return app.send_static_file("index.html")

def get_factual_model(torch, checkpoint):
    global model
    if model is None:
        from factual_inference import FactualInference
        model = FactualInference(os.environ["DR_GPU_PIPELINE"], os.environ["DR_GPU_BASE"],
                                 os.environ["DR_GPU_TEMPORAL"], os.environ["DR_GPU_SCALER"],
                                 checkpoint)
        app.logger.warning("Loaded factual LoRA %s on %s", checkpoint, torch.cuda.get_device_name(0))
    return model


@app.post("/demo/q6")
def demo_q6():
    import json
    checkpoint = os.getenv("DR_GPU_FACTUAL_CHECKPOINT")
    demo = os.getenv("DR_GPU_Q6_DEMO")
    if not checkpoint or not demo:
        return jsonify(error="The Q6 demo requires the H100 setup."), 503
    try:
        import torch
        with Path(demo).open(encoding="utf-8") as stream:
            row = json.loads(stream.readline())
        with lock, torch.inference_mode():
            answer = get_factual_model(torch, checkpoint).answer_row(row)
        if not answer:
            return jsonify(error="Factual LoRA generated an empty answer."), 502
        return jsonify(answer=answer, model="factual-lora", id=row["id"])
    except Exception:
        app.logger.exception("Q6 demo inference failed")
        return jsonify(error="The H100 could not generate the Q6 demo answer."), 503


@app.post("/infer")
def infer():
    global model
    import math
    payload = request.get_json()
    if not isinstance(payload, dict):
        return jsonify(error="Expected a JSON object"), 400
    question = payload.get("question")
    features = payload.get("features")
    if features is None:
        features = [{"name": payload.get("signal", "Signal"), "values": payload.get("values")}]
    history = payload.get("history", [])
    if not isinstance(question, str) or not question.strip() or not isinstance(features, list) or not features:
        return jsonify(error="A question and telemetry channels are required."), 400
    if not isinstance(history, list) or not all(isinstance(line, str) for line in history):
        return jsonify(error="Invalid conversation history."), 400
    for feature in features:
        if not isinstance(feature, dict) or not isinstance(feature.get("name"), str):
            return jsonify(error="Invalid channel name."), 400
        values = feature.get("values")
        if not isinstance(values, list) or not 2 <= len(values) <= 2048 or not all(
            x is None or type(x) in (float, int) and math.isfinite(x) for x in values
        ):
            return jsonify(error="Invalid telemetry window."), 400
    try:
        import torch
        from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP
        from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
        with lock, torch.inference_mode():
            checkpoint = os.getenv("DR_GPU_FACTUAL_CHECKPOINT")
            if checkpoint:
                if any(len(feature["values"]) != 256 for feature in features):
                    return jsonify(error="Factual LoRA requires 256 consecutive samples. Replay to at least 25.6 seconds."), 400
                try:
                    answer = get_factual_model(torch, checkpoint).answer(question, features)
                except ValueError as error:
                    return jsonify(error=str(error)), 400
                if not answer:
                    return jsonify(error="Factual LoRA generated an empty answer."), 502
                return jsonify(answer=answer, model="factual-lora")
            if model is None:
                model = load_model(torch, OpenTSLMSP)
            context = []
            series = []
            missing = []
            for feature in features:
                values = feature["values"]
                available = [v for v in values if v is not None]
                if not available:
                    missing.append(feature["name"])
                    continue
                observed = torch.tensor(available, dtype=torch.float32)
                mean, std = observed.mean(), observed.std(unbiased=False)
                # Mean-impute gaps for the encoder and identify their positions in the prompt.
                gaps = [i for i,v in enumerate(values) if v is None]
                x = torch.tensor([v if v is not None else mean.item() for v in values])
                label = f"{feature['name']}, mean {mean:.5g}, standard deviation {std:.5g}"
                context.append(label + (f", missing indices {gaps}" if gaps else ""))
                series.append(((x-mean)/std.clamp_min(1e-8)).tolist())
            if not series:
                return jsonify(error="This window has no observed readings."), 400
            prompt = "Answer questions about this GPU job using the synchronized telemetry channels."
            if missing:
                prompt += " Channels without readings: " + ", ".join(missing)
            sample = dict(pre_prompt=prompt, time_series_text=context, time_series=series,
                          post_prompt="\n".join(history[-6:] + [question]))
            batch = extend_time_series_to_match_patch_size_and_aggregate([sample], patch_size=model.patch_size, normalize=False)
            return jsonify(answer=model.generate(batch, max_new_tokens=96, do_sample=False)[0].strip())
    except Exception:
        app.logger.exception("OpenTSLM inference unavailable")
        return jsonify(error="OpenTSLM is unavailable. Check the local model installation and checkpoint access."), 503


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("DR_GPU_PORT", "8765")))
