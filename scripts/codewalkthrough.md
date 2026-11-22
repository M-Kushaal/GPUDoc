# Walking through Dr. GPU

One recording can produce many training examples. Follow a single GPU utilization trace through the code to see where its units, split, target answer, and model input come from. For installation and the exact H100 commands, use the [runbook](README.md).

## 1. Start with one pretrained answer

The shortest path through the model is the `smoke` branch of `main()`. It constructs a 64-step trace representing 32 seconds at 80% GPU utilization followed by 32 seconds at 40%. With a mean of 60 and scale of 20, the numeric input consists of 32 values of +1 followed by 32 values of −1. The question asks which direction utilization moved. A correct answer is “fall.” You can inspect the raw generation before introducing file readers, annotations, or training. [model.py](model.py)

`get_model()` loads the local Llama snapshot and temporal checkpoint, freezes the parameters, and puts the model in evaluation mode. Every inference path then uses `batch()` to assemble text and numeric signals in the format expected by OpenTSLM. Each channel contributes its standardized values and a text description giving the channel name, physical unit, and inverse scaling formula. The upstream collator pads the series to the model's patch size. [model.py](model.py)

## 2. Follow a real recording into a split

`manifest.build()` joins two pieces of information. The inventory identifies the file, entity filter, source, and recording group. The schema tells the reader how to interpret the columns for that source. Runs can have explicit splits, or the builder can assign whole groups using a seed. Grouping matters because devices from one job can experience the same stall. Putting one device in training and a sibling in test can make a model look better on unfamiliar incidents than it really is. [manifest.py](manifest.py) · [Example schemas](schema_examples.json)

`read_run()` selects the requested device, pivots long-form observations when configured, sorts timestamps, and converts time to seconds relative to the run start. Each channel gets its own physical unit conversion. For example, a source value of 0.80 for fractional utilization becomes 80% with a factor of 100. A source that already reports 80% uses a factor of 1. A duplicate timestamp after entity selection is an error worth investigating before windowing. [telemetry.py](telemetry.py)

## 3. See how a window becomes a supervised example

`prepare()` makes two passes over the files. In the first pass, it fits a mean and scale for each source/channel pair using finite training observations. In the second, it uses those same statistics for every split. This distinction matters if a held-out run spends most of its time at low power. Its low readings should remain visible relative to the training distribution. [telemetry.py](telemetry.py)

For each non-overlapping, full-width window, the second pass checks the sampling cadence. A gap outside tolerance skips the window. Missing observations remove the affected channel for that window. The remaining channels each carry a physical array, `raw`, and a standardized array, `z`. The chart reads the first and the model reads the second. If a run yields fewer questions than expected, inspect `quality.json` for skipped windows, excluded channels, and unused tail steps.

For a utilization trend question, `trend()` subtracts the first-half median from the second-half median in **percentage points**. A change from 80% to 40% gives −40 points and the target `down`. A change within five points gives `stable`. Thresholds live in `DEADBAND` and use each channel's physical units. [telemetry.py](telemetry.py)

The same window can also have a reviewed explanation or an event target. `event_task()` only labels windows fully covered by the supplied review intervals. Suppose a known event occupies recording steps [60, 67). In a window starting at step 64, the local interval answer is `0 3`. The end is exclusive. Each question receives a distinct ID while retaining the run's group and split. The prepared directory holds one JSONL file per split, the manifest, scaler, counts, and quality report. [telemetry.py](telemetry.py)

## 4. Trace one optimizer update

1. `Examples` indexes each JSONL row by byte offset. The training loop shuffles indices and reads individual examples on demand.
2. `batch()` builds the same numeric inputs and question used in inference. For training it also supplies the target answer followed by the end-of-sequence token. Reference provenance and event labels stay outside the prompt.
3. `train()` enables gradients on the temporal encoder and projector. The frozen Llama backbone participates in the forward and backward computation so the answer loss can update the temporal components.
4. Each forward pass handles one example. With `--accum 8`, up to eight examples contribute gradients before clipping and an AdamW update. The final partial batch uses its actual example count as the divisor.
5. At each epoch boundary the model switches to evaluation mode and measures mean validation loss. `best.pt` holds the temporal weights from the lowest-loss epoch. `latest.pt` also holds optimizer state and the training configuration for resuming. Both depend on the original base snapshot. [model.py](model.py)

## 5. Inspect the result that will actually be scored

`predict()` runs greedy generation and writes each raw answer alongside its question and ID. Run it once on the frozen model and again after loading `best.pt`, using the same test file. `score()` checks ID coverage and reference agreement before comparing answers. It reports trend accuracy, direction-specific recall, binary event counts, and interval overlap. A malformed interval earns zero overlap. Reviewed explanations are retained for human assessment of evidence and causal claims. [model.py](model.py) · [score.py](score.py)

The Streamlit app lets you inspect an answer against the original measurements. Select a question ID to see the raw channel plots and saved prediction. For trend examples, expanding the reference shows the measured median change. Live mode calls the same model adapter with the operator's question and the selected window. [app.py](app.py)

## Other paths through the code

| When you need to… | Where to look |
| --- | --- |
| Record a slowdown whose intervention time you control | The capture script runs matrix multiplication and samples telemetry independently with NVIDIA's driver tool. Use step durations to verify the effect of the injected delay. [capture.py](capture.py) |
| Inspect Alibaba worker utilization | The context reader streams the sensor CSV in chunks and preserves the instance-level meaning of its lifetime averages. [alibaba_context.py](alibaba_context.py) |
| Build a TimeNet release | The connector groups consecutive questions for a window into one record with physical signals and answer tasks. The exporter writes the release, reopens it, checks record count, and compares first-window signals to the prepared data. [connector.py](timef_connector/connector.py) · [timef_export.py](timef_export.py) |
| Understand the offline checks | The checks generate a fixture in a temporary directory, perturb held-out data to verify scaler isolation, exercise missing channels and interval scoring, and train a tiny CPU model to verify checkpoint recovery. Actual OpenTSLM inference has its own H100 smoke command. [checks.py](checks.py) |
