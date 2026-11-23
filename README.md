# Dr. GPU

**Replay GPU telemetry and ask what an operator should check next.** Dr. GPU combines a 12-chart Reveal replay dashboard, live OpenTSLM inference on an NVIDIA H100, and a separate CPU report that computes measurements directly from the trace. Built with Llama.

[Run the demo](#run-the-demo) · [Model weights](#model-weights) · [Evaluation](#evaluation) · [Training plan](sft_plan.md)

![Dr. GPU dashboard with twelve aligned telemetry charts and replay controls](docs/images/dashboard.png)

## Live demo

Click **Live Replay**. The dashboard shows a slowed ViT-L trace and opens the assistant after GPU utilization drops. It asks **“What should the operator check next?”** The H100 generates an answer from the original 64 samples and the evaluated Q6 prompt.

> Check batch delivery and step timing. GPU 0 power draw fell and GPU 0 utilization fell in this window.

![Dr. GPU assistant showing the live H100 recommendation and its evidence](docs/images/live-q6.png)

The display stretches a 6.4-second window to 60 seconds. The chart picker exposes **756 numeric channels** from that window. The original window and its [archived prediction](demo/prediction.jsonl) are included for reproducibility. Manual chat uses the most recent 256 display samples and can misstate facts. The replay button uses its dedicated original-waveform path.

## Evaluation

The waveform-only Reveal build contains **96,555 training**, **83,685 validation**, and **40,512 test question records**. The table compares the three checkpoints on the same **438 held-out questions**. Q1, Q3, and Q4 counts measure canonical feature statements recognized by the scorer. Their denominators count feature statements, while Q2 and Q6 use their own eligible windows, events, or decisions.

| Scored outcome | Frozen OpenTSLM | Epoch-2 waveform SFT | Factual LoRA |
| --- | ---: | ---: | ---: |
| Q1 · Recognized change statements | 0/615 | **71/615** | 26/615 |
| Q2 · Positive dip windows detected | 0/30 | 0/30 | 0/30 |
| Q2 · Both onset and duration correct | 0/32 | 0/32 | 0/32 |
| Q2 · Near-miss false alarms ↓ | 0/11 | 0/11 | 0/11 |
| Q3 · Recognized GPU comparisons | 0/635 | **354/635** | 180/635 |
| Q4 · Recognized precursor statements | 0/294 | 64/294 | **120/294** |
| Q6 · Acceptable diagnostic decisions | 0/62 | 39/62 | **57/62** |
| Blank responses ↓ | 123 | 1 | **0** |

Factual LoRA scored highest on Q4 and Q6. Epoch 2 scored highest on Q1 and Q3. All three checkpoints missed the scored positive dip windows. The zero near-miss false-alarm count belongs alongside that zero recall. The waveform training set also included some seven-feature records, so these runs do not measure generalization to an unseen seven-feature count. [Archived comparison](docs/held-out-results.md)

In a separate duration probe, the focused waveform SFT checkpoint caught **30/30** real dips and flagged **16/30** negative windows. A CPU convolution reading five adjacent samples got **21–23/24** duration pairs right using continuous cutoff margins, compared with **0/24** for a linear probe on frozen encoder features. The rule-based CPU report measures dips directly from the raw readings. Its reference checks establish implementation consistency with the label rules.

The **Q6 text adapter** is a separate experiment. It takes verified measurements and selected checks as text inputs. It matched **11/11 fresh real** and **24/24 synthetic** targets, as did the expanded CPU template. The real slice contains eight abstentions and three device-skew cases.

## Run the demo

Use Linux with Python 3.12 and BF16-capable CUDA. The evaluation ran on an H100. From a checkout of this repository, set up the pinned OpenTSLM revision with uv.

```bash
git clone https://github.com/OpenTSLM/OpenTSLM.git OpenTSLM
git -C OpenTSLM checkout 2968f4b891baab4307f7e9d0043e87677b593a30
(cd OpenTSLM && uv sync --frozen --no-dev --python 3.12)
uv pip install --python OpenTSLM/.venv/bin/python flask peft
OpenTSLM/.venv/bin/python -c 'import torch, opentslm, flask, peft; assert torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
```

Download the weights below. With those files in place, run these commands from the repository root.

```bash
export DR_GPU_PYTHON="$PWD/OpenTSLM/.venv/bin/python"
export DR_GPU_BASE="$PWD/models/llama-3.2-1b"
export DR_GPU_TEMPORAL="$PWD/models/opentslm-sp/model_checkpoint.pt"
export DR_GPU_FACTUAL_CHECKPOINT="$PWD/models/gpudoc/factual-lora/best.pt"
bash telemetry-replay/start-factual.sh
```

On a GPU VM, run this command from your laptop and keep the terminal open. Open **http://127.0.0.1:8766/** and click **Live Replay**.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8766:127.0.0.1:8765 USER@GPU_HOST
```

You can check the live route from the GPU machine with **curl --fail-with-body -X POST http://127.0.0.1:8765/demo/q6**. Check for **"model": "factual-lora"** and a nonempty answer. The server binds to loopback.

## Model weights

The two upstream downloads are required for waveform inference. Accept Meta’s access terms on the base model page, then authenticate with Hugging Face.

```bash
hf auth login
hf download meta-llama/Llama-3.2-1B \
  --revision 4e20de362430cd3b72f300e6b0f18e50e7166e08 \
  --include '*.json' 'model.safetensors' --local-dir models/llama-3.2-1b
hf download OpenTSLM/llama-3.2-1b-tsqa-sp model_checkpoint.pt \
  --revision 1904441f0d87c458d6e9376de04ada5f4c9ab5b7 \
  --local-dir models/opentslm-sp
```

| Trained artifact | Path in the model bundle | Use |
| --- | --- | --- |
| Epoch-2 waveform SFT | **epoch2/best.pt** | OpenTSLM encoder and projector checkpoint, strongest Q1/Q3 score in the comparison |
| Waveform factual LoRA | **factual-lora/best.pt** | Live demo checkpoint with encoder, projector, and Llama LoRA weights |
| Q6 text LoRA | **q6-text-lora/adapter_model.safetensors** and **adapter_config.json** | PEFT adapter for Llama 3.2 1B with verified facts as text input |

Download the three trained artifacts from the [GPUDoc model repository](https://huggingface.co/Kushaal12345/Llama-3.2-1B-GPUDoc). The pinned release includes the model card and checksums.

```bash
hf download Kushaal12345/Llama-3.2-1B-GPUDoc \
  --revision b4ee4441818d38378173de7355611d99030bdc1b \
  --local-dir models/gpudoc
(cd models/gpudoc && sha256sum -c SHA256SUMS)
```

## Data and reproduction

- **Dashboard and H100 server** live in [telemetry-replay](telemetry-replay/). The demo fixture, scaler, and saved prediction are in [demo](demo/).
- **Preparation, training, and scoring** live in [scripts](scripts/). The [training guide](scripts/README.md) and [experiment plan](sft_plan.md) describe split integrity, labels, and evaluation.
- **CPU diagnosis** is implemented in [scripts/reveal_report.py](scripts/reveal_report.py). It reads a member directly from a local **Reveal_GPU.zip**, with text output by default and structured output via **--json**.
- **Timing-sensitive findings** use the CPU rules in the offline report. The browser chat demonstrates the research waveform checkpoint.

The example telemetry is adapted from the [Reveal Telemetry Dataset by Chen et al.](https://huggingface.co/datasets/subsetchen/RevealTelemetryDatasetforMLInfraProfilingAnomalyDetection) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The replay repeats original observations for display. The model stack uses [OpenTSLM](https://github.com/OpenTSLM/OpenTSLM) and [Meta Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B).
