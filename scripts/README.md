# Dr. GPU on one H100

Start with one question on the original OpenTSLM checkpoint. Then prepare a few whole telemetry runs, record the pretrained answers, train the temporal encoder and projector, and score both systems on the same held-out questions. The training commands assume Linux on Nebius and a shell in the directory containing the scripts/ folder. Every generated example in the offline walkthrough is synthetic.

## 0. Set up the Nebius CPU-to-H100 data path

The CPU VM downloads the dataset to its local disk and uploads it over HTTPS to the filesystem bucket. The H100 reads the same files from its mounted Shared Filesystem. Run the workstation commands in PowerShell and the VM commands in Bash. The [Nebius setup guide](../NEBIUS/Nebius%20Shared%20Storage%20Setup.docx) also walks through the console and CLI workflows.

### Nebius Console and Cloud Shell

1. In the H100 project, open **Storage → Shared filesystems → Create filesystem**. Choose space for the archive, extracted data, model cache, and run outputs. Record the filesystem ID. If you already have **jkfilesystem**, use it.
2. In the same project, open **Storage → Object Storage → Create resource → Filesystem bucket**. Select the shared filesystem and leave the backing directory empty to expose its root. The examples use **timenet-fs-bucket** in **eu-north1**. If that bucket already exists, open the filesystem's **Attached buckets** tab and check the name and backing directory. A separate Standard bucket is optional. [Nebius filesystem bucket instructions](https://docs.nebius.com/object-storage/buckets/filesystem-buckets)
3. Create an uploader service account under **Administration → IAM → Service accounts** in the storage project and generate an S3 static key. Put it in a dedicated IAM group. For a fresh bucket with no existing policy rules, apply the bucket-scoped policy below from an authenticated Nebius Cloud Shell profile for the storage project. If the bucket already has rules, include those rules in the array because this update replaces the list. [Static keys](https://docs.nebius.com/iam/authorization/static-keys/manage) · [Bucket policies](https://docs.nebius.com/object-storage/buckets/bucket-policy) · [Object Storage roles](https://docs.nebius.com/object-storage/supported-actions)

```bash
nebius profile list
nebius iam whoami
BUCKET_ID='YOUR_FILESYSTEM_BUCKET_ID'
GROUP_ID='YOUR_UPLOADER_GROUP_ID'
nebius storage bucket get --id "$BUCKET_ID"
nebius storage bucket update --id "$BUCKET_ID" --bucket-policy-rules \
  "[{\"paths\":[\"*\"],\"roles\":[\"storage.uploader\",\"storage.object-lister\"],\"group_id\":\"$GROUP_ID\"}]"
```

4. In a project with CPU quota, open **Compute → Virtual machines → Create resource → Virtual machine**. The original uploader used 2 AMD EPYC vCPUs, 8 GiB RAM, Ubuntu 24.04, and a 64 GiB boot disk in **eu-west1**. Choose a disk with enough free staging space for the files you will download. Add an SSH public key, allow inbound TCP 22 from your source IP if using direct SSH, and allow outbound HTTPS. Copy the VM username and address from the console. [Nebius VM quickstart](https://docs.nebius.com/compute/quickstart)

From PowerShell on your Windows workstation, run these commands from the repository root. The current CPU VM connection uses the SSH key at C:\Users\kusha\.ssh\id_ed25519. If you recreate the VM or its public IP changes, use the current IP shown in the Nebius console. Skip the archive and copy commands if the same code is already on the H100.

```powershell
python -m tarfile -c gpudoc-scripts.tar.gz scripts/
scp -i "$env:USERPROFILE\.ssh\id_ed25519" gpudoc-scripts.tar.gz kushaal@185.175.111.209:~/
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" kushaal@185.175.111.209
```

### CPU VM setup and S3 smoke test

Install AWS CLI v2 on the original x86-64 Ubuntu preset. Enter the uploader's S3 access key and secret at the prompts. Use the **bucket region** for the profile's default region and **json** for output format, even when the CPU VM is in eu-west1. Use your actual bucket name and region-specific endpoint. The checksum options request checksums only when the API requires them because filesystem buckets have limited checksum support. [Nebius AWS CLI guide](https://docs.nebius.com/object-storage/interfaces/aws-cli)

```bash
sudo apt update
sudo apt install -y curl unzip ca-certificates
curl -fL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o awscliv2.zip
unzip awscliv2.zip
sudo ./aws/install
aws --version
aws configure --profile nebius-uploader

export AWS_PROFILE=nebius-uploader
export AWS_ENDPOINT_URL=https://storage.eu-north1.nebius.cloud
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required
export AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
export BUCKET=timenet-fs-bucket
aws s3 ls "s3://$BUCKET/"
printf '%s\n' 'Nebius filesystem bucket test' > "$HOME/test.txt"
aws s3 cp "$HOME/test.txt" "s3://$BUCKET/test.txt"
aws s3 ls "s3://$BUCKET/test.txt"
```

A blank initial listing is normal for an empty bucket. If the named bucket returns AccessDenied, verify the profile, group membership, and bucket policy. Run the export lines again after reconnecting to the CPU VM.

### Optional Codex CLI on either VM

Run this on each VM where you want a Codex terminal. Enable device-code login in your ChatGPT account security settings or ask your workspace admin to enable it if required. Open the sign-in URL on your workstation and enter the one-time code displayed by the VM.

```bash
curl -fsSL https://chatgpt.com/codex/install.sh | sh
# If the installer requests it, open a new shell or apply its PATH instructions.
codex --version
codex login --device-auth
codex login status
```

Run **codex** in the project directory after signing in. The same account can sign in on each authorized VM. Install the CLI and keep login state local to each VM. Shared code, data, and model files become available on any VM that mounts the filesystem with the right permissions. Installing Codex on the CPU VM does not make it a command on the H100, and the CPU VM accesses the storage through S3 in this setup. Keep Codex credentials and other credential caches in your own home directory. Codex is optional and the commands below run directly in Bash. [Codex CLI installation](https://learn.chatgpt.com/docs/codex/cli) · [Headless authentication](https://learn.chatgpt.com/docs/auth#login-on-headless-devices)

### Download and upload Reveal on the CPU VM

The first pilot uses the full **Reveal_GPU.zip** archive and **meta_gpu.csv**. The publisher lists the GPU archive at about **4.5 GB** and the separate CPU archive at **17.1 GB**. The uploader VM's CPU hardware does not determine which archive to choose. Use the GPU archive for GPU telemetry; the CPU archive, Marconi100, and Alibaba are optional. Plan for ZIP staging space on the CPU VM and additional extraction space on the Shared Filesystem. [Reveal file inventory](https://huggingface.co/datasets/subsetchen/RevealTelemetryDatasetforMLInfraProfilingAnomalyDetection/tree/main)

```bash
mkdir -p "$HOME/gpudoc-stage"
cd "$HOME/gpudoc-stage"
df -h .
REVEAL_URL='https://huggingface.co/datasets/subsetchen/RevealTelemetryDatasetforMLInfraProfilingAnomalyDetection/resolve/main'
curl -fL --retry 3 -C - "$REVEAL_URL/Reveal_GPU.zip" -o Reveal_GPU.zip
curl -fL --retry 3 "$REVEAL_URL/meta_gpu.csv" -o meta_gpu.csv
unzip -tq Reveal_GPU.zip &&
  sha256sum Reveal_GPU.zip meta_gpu.csv > SHA256SUMS &&
  aws s3 cp Reveal_GPU.zip "s3://$BUCKET/incoming/reveal/Reveal_GPU.zip" &&
  aws s3 cp meta_gpu.csv "s3://$BUCKET/incoming/reveal/meta_gpu.csv" &&
  aws s3 cp SHA256SUMS "s3://$BUCKET/incoming/reveal/SHA256SUMS"
aws s3 ls "s3://$BUCKET/incoming/reveal/"

# If you copied the code archive to the uploader, stage it through S3 as well.
aws s3 cp "$HOME/gpudoc-scripts.tar.gz" \
  "s3://$BUCKET/incoming/gpudoc-scripts.tar.gz"
```

For the optional Marconi100 and Alibaba inputs in section 4, run this on the CPU VM with the same AWS profile and bucket. Marconi100 publishes one archive per rack. This example fetches rack 0 (about 270 MB of the 24.8 GB release). For Alibaba, fetch the sensor table archive and its matching header. Check publisher file sizes and checksums before staging larger subsets.

```bash
cd "$HOME/gpudoc-stage"

# Optional Marconi100 rack 0.
curl -fL --retry 3 -C - https://zenodo.org/records/7541722/files/0.tar -o 0.tar &&
  printf '%s  %s
' ae8a04b847562dfa807863100dc6777d 0.tar | md5sum -c - &&
  aws s3 cp 0.tar "s3://$BUCKET/incoming/m100/0.tar"

# Optional Alibaba lifetime sensor table and its header.
curl -fL --retry 3 -C -   https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/pai_sensor_table.tar.gz   -o pai_sensor_table.tar.gz &&
  curl -fL --retry 3     https://raw.githubusercontent.com/alibaba/clusterdata/master/cluster-trace-gpu-v2020/data/pai_sensor_table.header     -o pai_sensor_table.header &&
  aws s3 cp pai_sensor_table.tar.gz "s3://$BUCKET/incoming/alibaba/pai_sensor_table.tar.gz" &&
  aws s3 cp pai_sensor_table.header "s3://$BUCKET/incoming/alibaba/pai_sensor_table.header"
```

If the CPU VM has finished uploading, stop it in the Nebius console. The files remain on the Shared Filesystem.

### Attach the filesystem and verify files on the H100

Use the same project as the Shared Filesystem. When creating the H100, attach the existing filesystem in the VM wizard's **Storage** step and set the mount tag to **shared**. For an existing VM, stop it, open **Filesystems → Attach resource → Filesystem**, select the filesystem, set the mount tag, and start the VM. After SSH into the H100, run **findmnt -t virtiofs** to check for the mount. If the filesystem is already mounted, use its actual path in the examples. Otherwise run **sudo mkdir -p /mnt/shared** and **sudo mount -t virtiofs shared /mnt/shared**. [Nebius filesystem attachment and mounting](https://docs.nebius.com/compute/storage/use)

Run this on the H100. It assumes the bucket backs the filesystem root. If the bucket backs a subdirectory, include it between **/mnt/shared** and **incoming** when looking up uploaded files.

```bash
export SHARED=/mnt/shared
findmnt --mountpoint "$SHARED"
cat "$SHARED/test.txt"
(cd "$SHARED/incoming/reveal" && sha256sum -c SHA256SUMS)

# Create a writable project directory on the mount on first setup.
export WORK="$SHARED/gpudoc"
sudo install -d -m 0755 -o "$(id -u)" -g "$(id -g)" "$WORK"
tar -xzf "$SHARED/incoming/gpudoc-scripts.tar.gz" -C "$WORK"
cd "$WORK"
```

Continue from the directory that contains **scripts/**. If the code is already available there, skip the extraction line. Use a fresh output directory for each SFT run.

## 1. Set up persistent storage and the environment

Use the mounted project directory from section 0. Keep recordings, the model cache, and checkpoints on the persistent filesystem. The model entry point accepts local paths to the base snapshot and temporal checkpoint.

```bash
export WORK=/mnt/shared/gpudoc     # change to your writable mounted project path
mkdir -p "$WORK"/{models,raw,runs}
export HF_HOME="$WORK/hf-cache"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export UV_CACHE_DIR="$WORK/uv-cache"
nvidia-smi
df -h "$WORK"
```

On the H100, install Git and unzip if needed with sudo apt install -y git unzip. Install uv using its [installation instructions](https://docs.astral.sh/uv/getting-started/installation/) if it is missing. Use Python 3.12 and the upstream project's locked dependencies for OpenTSLM. The following setup assumes Git and uv are available. Use a new environment if your VM already runs another ML stack. Capture the actual revision and dependency versions so all experiments use the same software.

```bash
git clone https://github.com/OpenTSLM/OpenTSLM.git "$WORK/OpenTSLM"
(cd "$WORK/OpenTSLM" && uv sync --frozen --python 3.12)
source "$WORK/OpenTSLM/.venv/bin/activate"
uv pip install pyarrow streamlit
git -C "$WORK/OpenTSLM" rev-parse HEAD > "$WORK/opentslm-revision.txt"
python -c "import torch, opentslm; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()"
uv pip freeze > "$WORK/environment.txt"
```

If the device check fails, check the VM's GPU attachment and driver with `nvidia-smi`, then install a CUDA-enabled PyTorch build compatible with that driver in the active environment. An H100 processes the language backbone in BF16. The encoder and projector retain their original parameter precision, with BF16 autocast during the forward pass. [OpenTSLM installation and SP checkpoint](https://github.com/OpenTSLM/OpenTSLM)

## 2. First pretrained inference

When ready on Nebius, authenticate to Hugging Face with access to the Meta Llama 3.2 1B repository. On current Hub CLI installations use `hf auth login`. On older installations use `huggingface-cli login`. This one-time Python command fetches the two compatible components and prints their immutable snapshot paths. Keep the Hub cache on the persistent disk.

```bash
export BASE=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("meta-llama/Llama-3.2-1B", allow_patterns=["*.safetensors","*.json","*.model","*.jinja"]))')
export TS=$(python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("OpenTSLM/llama-3.2-1b-tsqa-sp","model_checkpoint.pt"))')
printf '%s\n' "$BASE" "$TS" > "$WORK/model-paths.txt"
python scripts/model.py smoke --base "$BASE" --temporal "$TS"
```

The smoke command constructs two plateaus in GPU utilization and asks the **frozen pretrained** model which direction utilization moved. Inspect the raw text. An incorrect answer still tells you the baseline's behavior. The two file paths can be reused after restarting the instance. The implementation constructs upstream `OpenTSLMSP` with the local Llama path and calls `load_from_file`, matching the components used by the upstream loader. [OpenTSLM source](https://github.com/OpenTSLM/OpenTSLM/blob/main/src/opentslm/model/llm/OpenTSLM.py) · [Checkpoint card](https://huggingface.co/OpenTSLM/llama-3.2-1b-tsqa-sp)

## 3. Exercise the application and data path

```bash
python scripts/checks.py
python scripts/telemetry.py fixture "$WORK/fixture"
python scripts/telemetry.py prepare "$WORK/fixture/manifest.json" "$WORK/fixture-ready" --width 64
export DATA="$WORK/fixture-ready"
streamlit run scripts/app.py -- "$DATA/validation.jsonl"
```

The fixture has 18 independent runs, two measured channels per run and two windows per recording. Expected question counts are 48/12/12. Each trend question compares the two half-window medians. The report shows raw channel values, units and the signed change. The local integration check uses temporary files and a tiny regression model to exercise training bookkeeping. The H100 smoke command above exercises the actual temporal model.

## 4. Bring a small public subset into the pipeline

**Reveal** is the first dataset for GPU diagnosis. Section 0 downloads the full GPU archive and transfers it to the filesystem bucket. Extract selected complete recordings on the H100. Keep their metadata and match the device index and host across channels. The publisher provides a metric dictionary to help map the source fields. [Metric definitions](https://huggingface.co/datasets/subsetchen/RevealTelemetryDatasetforMLInfraProfilingAnomalyDetection/blob/main/MetricsDescription.md)

```bash
REVEAL_INPUT="/mnt/shared/incoming/reveal" # adjust to the actual mounted bucket directory
mkdir -p "$WORK/raw/reveal"
cp "$REVEAL_INPUT/meta_gpu.csv" "$WORK/raw/reveal/"
unzip -l "$REVEAL_INPUT/Reveal_GPU.zip" | less
# Substitute an actual recording member or directory pattern from the listing.
unzip "$REVEAL_INPUT/Reveal_GPU.zip" 'SELECTED_RUN/*' -d "$WORK/raw/reveal"
python scripts/telemetry.py inspect /path/to/selected-recording.csv
```

Choose recordings from at least three independent groups before building a real train, validation, and test split. The archive is raw telemetry. Use the schema and inventory steps below to generate the prepared JSONL files and scaler for training.

**Marconi100** is a node-level benchmark with 900-second bins. Start with one rack, keep one node per recording, and inspect both the Parquet schema and its timestamp index. Choose a specific statistic and unit such as node power mean in watts. A maximum, standard deviation and mean describe different signals. Nagios labels can supply reviewed anomaly questions when their encoding is verified. The split group can be the node or rack depending on the intended generalization. [Marconi100 file list and data definition](https://zenodo.org/records/7541722)

```bash
mkdir -p "$WORK/raw/m100"
M100_ARCHIVE="/mnt/shared/incoming/m100/0.tar" # adjust to the mounted bucket directory
tar -tf "$M100_ARCHIVE" | head
# Substitute an actual Parquet member from the listing.
tar -xf "$M100_ARCHIVE" -C "$WORK/raw/m100" 'SELECTED_NODE.parquet'
python scripts/telemetry.py inspect /path/to/node.parquet
```

**Alibaba** provides per-instance lifetime summaries. Use its own script to stream the headerless sensor table into an operator context table. Use the publisher's header and checksums. Each output row retains worker, machine and GPU identity. It is useful for questions such as which workers averaged low utilization. The temporal model requires a sequence sampled over time. [Official headers, downloads and aggregation semantics](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020)

```bash
ALIBABA_INPUT="/mnt/shared/incoming/alibaba" # adjust to the mounted bucket directory
mkdir -p "$WORK/raw/alibaba"
tar -tzf "$ALIBABA_INPUT/pai_sensor_table.tar.gz"
# Replace the member name with the exact CSV path from the archive listing.
tar -xOzf "$ALIBABA_INPUT/pai_sensor_table.tar.gz" 'pai_sensor_table.csv' \
  > "$WORK/raw/alibaba/pai_sensor_table.csv"
python scripts/alibaba_context.py "$WORK/raw/alibaba/pai_sensor_table.csv" \
  "$ALIBABA_INPUT/pai_sensor_table.header" "$WORK/alibaba-context.csv"
```

### Map the source headers once per schema

Copy `scripts/schema_examples.json` to `$WORK/schemas.json`. The Reveal and Marconi100 examples contain explicit replacement fields. Set each `column` to its exact spelling in the selected file. Remove unavailable channels. CSV readers accept `sep`, including a tab or the regular expression `\\s+`. Parquet readers accept a timestamp column or named timestamp index. Each run should fit host RAM. For other source formats, export the selected run to a wide CSV or Parquet table preserving its original timestamps and units.

For a long table with columns such as `timestamp,host_id,metric_name,value`, add `"long":{"metric":"metric_name","value":"value"}` to the schema. Each mapping's `column` now names an exact metric value. Set the run's `where` filter to select one host/device. The loader pivots selected observations by timestamp and rejects duplicate observations. Inspect timestamps and cadence empirically. A fixed 100 ms nominal cadence is a starting hypothesis for Reveal.

| Manifest field | How to set it |
| --- | --- |
| `time`, `time_unit` | Choose a timestamp field and one of `s`, `ms`, `us`, `ns`, `datetime`. Date strings should have a known timezone. Numeric units are explicit. |
| `cadence_s` | Expected seconds between observations. Timing gaps or jitter above 10% skip the affected window. If clocks jitter heavily, pre-bin within each individual run, retain empty bins as missing, and record the aggregation. |
| `features` | Maps a canonical channel name to its source header, scale factor and offset. Canonical units and trend thresholds are in `telemetry.py`. Use separate source schema IDs for different statistic definitions or hardware contexts. |
| `factor`, `offset` | Physical value = source value × factor + offset. For utilization in [0,1], use 100. For milliwatts use 0.001 to get watts. Percent and watt inputs already in canonical units use factor 1. |
| `group` | Put related runs, devices from one job, replicates and derived recordings in the same partition. To test unseen workloads, use workload family as group. |
| `where` | Optional JSON object of exact identifier filters for a shared file. Keep one observation per device per timestamp. |

Create `$WORK/inventory.csv` with real paths relative to that CSV. For an experiment using multiple sources, supply training coverage for each source/channel that should be scored. Three rows below illustrate the file structure. Use enough independent groups for meaningful results.

```csv
id,group,source,file,split
r01,workload_A,reveal,raw/reveal/run01.csv,train
r02,workload_B,reveal,raw/reveal/run02.csv,validation
r03,workload_C,reveal,raw/reveal/run03.csv,test
```

```bash
python scripts/manifest.py "$WORK/schemas.json" "$WORK/inventory.csv" "$WORK/manifest.json"
python scripts/telemetry.py prepare "$WORK/manifest.json" "$WORK/reveal-v1" --width 128
export DATA="$WORK/reveal-v1"
cat "$DATA/counts.json"
```

Omit the entire split column for seeded assignment of whole groups. Audit the generated manifest before preparation. Use separate prepared directories for Reveal and Marconi100 when their cadences demand different window lengths. A 128-step window spans about 12.8 seconds at 10 Hz and 32 hours at one sample per 15 minutes.

**Normalization.** The first pass computes physical-unit means and population variances by source and channel using only training runs. In the second pass the same frozen scaler transforms every partition. A constant training channel uses scale 1. Each accepted channel retains both physical values and standardized values. The model gets standardized numeric tensors plus each channel's scale, mean, unit and cadence. This preserves absolute level information. The filter drops incomplete channels within a window, skips windows with no usable channels, and skips channels with no training statistics. Compare counts and the distribution of missing channels across workloads. Use a new dataset version whenever mappings, grouping or statistics change.

### Create supervision for diagnosis

The automatic task labels are measurable changes of direction. For explanations, add reviewed rows to the top-level `annotations` list in your input manifest before running `prepare`. `start_step` refers to the index in the sorted, filtered run and must coincide with the start of a retained window. For example, the following illustrates the format of an observation an engineer would verify against a particular recording.

```json
{"run":"r01","start_step":0,"question":"What changed and what would you check next?","answer":"Utilization fell while board power declined. Check input wait time and step duration to distinguish input starvation from a normal phase transition.","provenance":"expert-reviewed observation"}
```

Assign mechanism labels only where the intervention or an independent incident log establishes the cause. Keep cause names, labels, filenames and operator notes out of the input channels. Prepared examples retain the parent recording's split. Maintain separate examples for normal phase transitions, missing sensors and inconclusive explanations. Review 50–100 training examples before increasing the corpus. Inspect a fixed independent evaluation set with a second reviewer where possible.

For anomaly detection and localization, add an `event_labels` object to an individual run in the manifest. The following example means a reviewer checked steps 0 through 511 and found an event at steps 140 through 159 inclusive. Supply step indices on the sorted recording after filtering the entity. For Marconi100, translate the publisher's verified Nagios states into these intervals, leaving unknown or unmonitored bins outside reviewed coverage. Overlapping any event gives a positive window. A fully reviewed window without an event gives a negative. A positive window with one contiguous event also gets an interval question. References stay out of the model prompt. The score script reports binary confusion counts and mean interval IoU over eligible positive windows, with malformed intervals scored zero.

```json
"event_labels": {"reviewed":[[0,512]], "positive":[[140,160]], "provenance":"independently reviewed incident log"}
```

To collect controlled cases on the H100, identify its UUID with `nvidia-smi -L`. Run each condition in a fresh directory. Repeat independent workloads and randomize control/intervention order for an actual experiment.

```bash
export GPU_UUID=GPU-REPLACE_WITH_ACTUAL_UUID
CUDA_VISIBLE_DEVICES="$GPU_UUID" python scripts/capture.py "$WORK/control01" --gpu-uuid "$GPU_UUID"
CUDA_VISIBLE_DEVICES="$GPU_UUID" python scripts/capture.py "$WORK/delay01" --gpu-uuid "$GPU_UUID" --delay-ms 15
```

Use the supplied `capture` schema for `gpu.csv`. Inspect the measured step duration in `steps.csv` and check that it increased during the intervention before assigning a cause label. Keep its intervention flag and the protocol file for annotation and evaluation. If converting the two clocks to a common axis, resolve the driver's timestamp timezone on that VM first.

## 5. Build a local TimeNet release

Use a separate environment for the pre-release TimeNet SDK. The exporter uses the Record/Source/Signal API, numeric raw signals, QA tasks and stored split assignments. A record represents one selected window. The original run ID and offset in seconds locate it in the recording. The local prepared directory feeds both the model and the export. The exporter reads the TimeF release back to verify its first window and record count.

```bash
uv venv "$WORK/timef-env" --python 3.12
uv pip install --python "$WORK/timef-env/bin/python" 'timenet @ git+https://github.com/OpenTSLM/TimeNet.git#subdirectory=packages/timenet'
"$WORK/timef-env/bin/python" scripts/timef_export.py "$WORK/fixture-ready" "$WORK/registry"
```

The included card describes the synthetic fixture. For a public contribution, copy the connector into a dataset-specific package, fill in the source identity, version, attribution and applicable license, and replace the local-input resolver with a pinned source fetch or reproducible build recipe for that release. Check the card against the SDK version used and the current catalog for an existing integration. Run the upstream connector checks and include the small round-trip example in the PR. [Connector guide](https://docs.timenet.ai/connectors.html) · [TimeF writer](https://docs.timenet.ai/timef-writer.html)

## 6. Baseline, pilot and supervised fine-tuning

All model commands below use the OpenTSLM environment and Bash. Keep `DATA` pointing to the same prepared version throughout a comparison. Run the fixture first, then repeat with a fresh experiment directory for Reveal. Capture baseline outputs on validation before fitting anything.

```bash
export RUN="$WORK/runs/reveal-01"  # choose a fresh name for each experiment
mkdir -p "$RUN"
COMMON=(--base "$BASE" --temporal "$TS" --data "$DATA")
python scripts/model.py infer "${COMMON[@]}" --split validation --out "$RUN/base-val.jsonl"
python scripts/score.py "$DATA/validation.jsonl" "$RUN/base-val.jsonl"
python scripts/model.py train "${COMMON[@]}" --limit 16 --val-limit 8 --accum 4 --epochs 3 --out "$RUN/tiny"
python scripts/model.py infer "${COMMON[@]}" --checkpoint "$RUN/tiny/best.pt" --limit 3 --out "$RUN/reload.jsonl"
```

Check the raw answer, finite losses, nonzero gradients, checkpoint reload and peak VRAM. For a tiny overfit diagnostic, evaluate a few examples from `--split train` after training and watch training loss across repeated epochs. Prefix limits are deterministic and suited to smoke tests. Build a representative group-stratified pilot manifest for comparing models.

```bash
python scripts/model.py train "${COMMON[@]}" --out "$RUN/sft" --epochs 2 --lr 1e-5 --accum 8
python scripts/model.py infer "${COMMON[@]}" --split validation --checkpoint "$RUN/sft/best.pt" --out "$RUN/sft-val.jsonl"
python scripts/score.py "$DATA/validation.jsonl" "$RUN/base-val.jsonl" "$RUN/sft-val.jsonl"
```

The training loop freezes the Llama backbone and updates the pretrained temporal encoder and projector using AdamW. The backbone remains in evaluation mode while gradients flow through it into the temporal components. Each forward pass carries one multivariate example. Upstream masks prompt tokens in the language-model loss, and a single answer per pass avoids padded target tokens. Gradient accumulation averages the loss over the actual number of examples per optimizer update, including the final partial update. The default learning rate is conservative for pretrained parameters. Increase dataset diversity and reviewed supervision before increasing the epoch count. [Upstream loss and generation implementation](https://github.com/OpenTSLM/OpenTSLM/blob/main/src/opentslm/model/llm/OpenTSLMSP.py)

Each epoch writes a compact `latest.pt` with updated modules, optimizer and epoch, and keeps `best.pt` from the lowest validation loss. Best-checkpoint selection uses loss as the automated pilot criterion. Use held-out factuality and coverage to decide what to demonstrate. To resume an interrupted epoch-boundary checkpoint, rerun the training command with `--resume` and the desired **total** number of epochs. The script checks the train and validation file hashes, scaler, model identity and optimizer settings. Work since the last completed epoch is repeated. Keep the original immutable base snapshot at the same path. If the first epoch is too long for your allocation, shrink the pilot manifest first.

## 7. Held-out evaluation and demo

Freeze the checkpoint, mappings and prompts after validation. Generate both outputs on the same test set. Each output path must be new. A partial inference output after interruption can be retained for debugging and a fresh filename used for a complete run.

```bash
python scripts/model.py infer "${COMMON[@]}" --split test --out "$RUN/base-test.jsonl"
python scripts/model.py infer "${COMMON[@]}" --split test --checkpoint "$RUN/sft/best.pt" --out "$RUN/sft-test.jsonl"
python scripts/score.py "$DATA/test.jsonl" "$RUN/base-test.jsonl" "$RUN/sft-test.jsonl" > "$RUN/report.txt"
streamlit run scripts/app.py -- "$DATA/test.jsonl" "$RUN/sft-test.jsonl"
```

The score checks exact ID coverage and reports direction accuracy, recall per direction, and independent group count. Invalid answers count as misses. Free-text diagnosis questions are emitted for expert review. Score factual claims against the raw signal, flag unsupported causal statements, and assess whether the proposed next check would distinguish the hypotheses. Report results by source and workload. A trend score measures descriptive QA. A verified incident benchmark requires affected entities, reference event intervals and controls before reporting localization or cause-identification performance.

For a live demo on the H100, keep the exported `BASE` and `TS` shell variables, set `GPUDOC_LIVE=1` and optionally `GPUDOC_CHECKPOINT="$RUN/sft/best.pt"` in the environment when launching Streamlit. Select a window, enter an operator question, and click **Run live inference**. The application loads the model once and reads the scaler beside the selected split. Leave the checkpoint variable unset to demonstrate the pretrained model. Use `quality.json` in the prepared directory to see how many windows each recording contributed and how many had gaps or unusable channels.

Record the source revision, manifest, scaler, run counts, model snapshot paths, checkpoint, predictions, GPU-hours and actual disk use with the demo. The earlier 80 GPU-hour plan is a ceiling. Profile the measured pilot duration before committing the main allocation. Reserve time for reruns, the dataset PR, both public posts and the submission. [Project plan](../plan.md)
