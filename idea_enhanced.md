# Dr. GPU: an evidence-based assistant for GPU performance investigations

We are building **Dr. GPU**, an assistant that reads multivariate GPU and host telemetry, identifies unusual behavior, and explains the evidence behind possible performance bottlenecks. An ML engineer should be able to select a workload interval and ask: **“What changed, which device or node was affected, and what should I investigate next?”**

This document expands the proposal in `start_docs/idea.txt`. It is a new document; the original proposal and rules remain unchanged. The implementation sequence, experiment protocol, and budget are in [plan.md](plan.md).

## 1. The problem and the intended result

GPU underutilization has several possible explanations: an input pipeline may stall, a workload may enter a different phase, host resources may become constrained, or a GPU may operate under a power limit. A utilization dip alone does not distinguish these cases. Dr. GPU will examine changes across available signals and compare devices only when their hardware, workload, and execution phase make that comparison meaningful.

The output should distinguish three things:

- **Observation:** a measured change, tied to a device, signal, and interval.
- **Hypothesis:** an explanation consistent with those observations, including competing explanations and missing evidence.
- **Next check:** a practical measurement or inspection that would help resolve the uncertainty.

We will evaluate root-cause identification only where the cause has been independently established. On ordinary public telemetry, the assistant provides diagnostic hypotheses. For example, lower power and utilization may support a starvation hypothesis, but do not by themselves prove a data-loader failure.

### What a user does

1. Opens a prepared telemetry run in the application.
2. Selects an interval and, where available, comparable devices.
3. Asks a question or chooses a task such as anomaly localization or slowdown explanation.
4. Reads a short answer next to the relevant plots and supporting numeric facts.
5. Inspects the suggested follow-up checks or exports the report.

The first release will analyze recorded runs. Live monitoring, automatic remediation, and demonstrated recovery of wasted GPU spend are later extensions.

### Questions an operator can ask

Dr. GPU is intended to help ML engineers and GPU cloud operators investigate changes in recorded workloads. The following questions define the initial question set. Answers should cite the measured signals and interval, distinguish observations from hypotheses, and identify missing evidence.

1. **What changed around this time, and by how much?** Summarize the signals that shifted, their before-and-after values and units, and whether the change was abrupt, gradual, or intermittent.
2. **When did the abnormal behavior start, how long did it last, and did it recur?** Locate the interval or intervals and report duration and recurrence.
3. **Is this behavior abnormal, or does it match a normal workload phase such as warm-up, checkpointing, or evaluation?** Compare with phase markers or a matched healthy run when available, and describe uncertainty when they are absent.
4. **Which GPU or node is affected? Is the issue isolated or shared?** Identify affected entities and compare deviations when per-device telemetry and comparable peers are available.
5. **How much slower is this run than a healthy run of the same workload?** Compare throughput or step time against a suitable baseline. If these application metrics are unavailable, report telemetry changes without claiming a measured slowdown.
6. **What changed before throughput dropped?** Build a timeline of GPU and host signals leading up to the slowdown, accounting for sampling resolution and gaps.
7. **Why is the job slow even though GPU utilization is high?** Compare performance metrics with available GPU and host signals, offer plausible explanations, and suggest measurements that would distinguish them.
8. **Why are the GPUs repeatedly going idle? Could they be waiting for data?** Check whether idle periods align with host CPU pressure, storage activity, input delays, or workload phases. Recommend checks such as input queue depth or batch-fetch time when those measurements are absent.
9. **Is the GPU overheating or being power-limited?** Examine temperature, power, clocks, performance, throttle flags, and configured limits where available.
10. **Is one worker holding up the distributed job, or could the network be involved?** Compare per-worker step times and communication metrics when matched worker traces are available.
11. **Why did the job stop making progress while it still appeared to be running?** Report the last observed progress and subsequent host and GPU activity, then identify relevant job or worker logs to inspect.
12. **Why did the job fail or disappear? Could it be an out-of-memory error, reset, or preemption?** Summarize the last observed activity and any corroborating application, GPU, or scheduler events. Telemetry ending alone only shows that samples stopped arriving.
13. **Did the job recover after a restart or configuration change?** Compare matched periods before and after the change, including time to resume, return to baseline, and recurrence.
14. **Is the GPU idle, or did telemetry collection stop?** Distinguish recorded zero values from stale or missing channels, and report which entities and intervals have enough data to assess.
15. **What should I check next to confirm the likely explanation?** Give prioritized follow-up measurements or inspections and explain what each could confirm or rule out.

The initial demo should prioritize measured-change description, interval localization, normal-phase comparison, performance comparison, telemetry-gap identification, and evidence-based next checks. A controlled input-delay capture can support an input-starvation investigation. Questions about distributed stragglers, job failure, and recovery need worker traces, application progress, scheduler events, or before-and-after captures to answer well. Public telemetry can support diagnostic hypotheses, while causal claims require independently verified causes.

## 2. Dataset strategy

We will start with a small subset rather than making full-data processing a prerequisite. Published sizes below describe source downloads or repository storage, not the size of our final training set. Sources were checked on **19 November 2026**.

| Dataset | Published scale | Proposed role |
| --- | --- | --- |
| Reveal | Original GPU `Reveal.zip`: **4.5 GB**; the broader Hugging Face repository displays **21.6 GB** | Primary source for high-resolution GPU and host traces; begin with a few complete runs |
| Marconi100 anomaly dataset | **24.8 GB** of rack archives; `0.tar` is **269.8 MB** | Separate node-level anomaly benchmark; start with one rack |
| Alibaba GPU Cluster Trace 2020 | Seven archives total roughly **1.4 GB**, summed from rounded sizes in the publisher's README | Optional workload/context analysis; its main sensor tables are instance-lifetime aggregates |

Size references: [Reveal archive](https://zenodo.org/records/17470313), [Reveal repository](https://huggingface.co/datasets/subsetchen/RevealTelemetryDatasetforMLInfraProfilingAnomalyDetection/tree/main), [Marconi100 files](https://zenodo.org/records/7541722), and [Alibaba README](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020).

**Reveal is the primary development dataset.** Its documentation describes 100 ms sampling and telemetry across GPU, CPU, memory, network, and storage. This gives us a plausible basis for investigating relationships between signals. Its GPU and CPU-only collections must be distinguished during selection. Available anomaly annotations need auditing; an automatically assigned anomaly label is not verified root-cause supervision. [Reveal dataset card](https://huggingface.co/datasets/subsetchen/RevealTelemetryDatasetforMLInfraProfilingAnomalyDetection).

**Marconi100 tests a different task and resolution.** This release contains per-node Parquet files with 15-minute aggregates and Nagios anomaly labels. It can support node-level anomaly detection, but cannot establish second-scale GPU events. Results will remain separate from Reveal results. [Marconi100 description](https://zenodo.org/records/7541722).

**Alibaba is a stretch dataset.** Its main sensor and machine-metric tables average measurements over an instance's lifetime. We should use them for utilization/context questions rather than invent a fine-grained temporal trace by repeating those averages. [Alibaba table definitions](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020#pai_sensor_table).

**Small controlled captures will fill the supervision gap.** If public annotations do not establish causes, we will record short, repeatable workloads with interventions such as an intentionally delayed input pipeline. Each capture will include a healthy control, intervention timing, telemetry, and measured step time or throughput. We will separate actual captures from synthetic signal edits and public observations.

## 3. Technical idea

The application will combine a time-series language model with deterministic evidence extraction. The model receives the selected numeric signals, channel descriptions, available workload context, and the question. A separate evidence component computes quantities such as medians, change magnitudes, missingness, and peer differences. The report connects the model's hypotheses to these inspectable measurements.

```mermaid
flowchart LR
    A[Public telemetry and controlled runs] --> B[Validate and standardize in TimeNet]
    B --> C[Select interval and compatible channels]
    C --> D[Deterministic evidence calculations]
    C --> E[OpenTSLM]
    D --> F[Validate report evidence]
    E --> F
    F --> G[Plots, findings, hypotheses, next checks]
```

We interpret the requested “OpenLSTM” as **OpenTSLM**, the model family linked by the challenge. A conventional LSTM may be added as a numeric baseline, but it is a separate model choice. The initial candidate is the published `OpenTSLM/llama-3.2-1b-tsqa-sp` checkpoint, subject to access, license, input compatibility, and memory checks. Its existing task training does not establish GPU diagnostic ability. [OpenTSLM quickstart](https://github.com/OpenTSLM/OpenTSLM#-quickstart-with-pretrained-models-on-huggingface).

Supervised fine-tuning will adapt a pretrained model to short telemetry questions and evidence-backed answers. Training targets will teach anomaly localization, comparison, concise explanations, and appropriate abstention. We will begin with a small supported trainable subset, then consider LoRA only if the chosen training path supports it correctly.

## 4. Milestones: how the idea develops

### Milestone 0 — Agree on the first task and inspect the data

Define a narrow first task: identify and describe abnormal utilization behavior within a selected run, with a device identity only when the source supports that identity. Inspect schemas, channel units, timestamps, metadata, and labels before committing to diagnostic classes. Fix the response format and the train/validation/test grouping rules.

**Result:** a concrete task, a source inventory, and an honest list of answerable questions.

### Milestone 1 — Build the basic application on a tiny fixture

Use a small real trace, with a deterministic synthetic fixture available while data preparation runs. Build run selection, plots, interval selection, a question input, and a structured report panel. Initially populate findings with deterministic measurements and a clearly identified baseline explanation.

**Result:** a working application whose complete input-to-report path can be demonstrated without waiting for training.

### Milestone 2 — Put the selected data into TimeNet

Write a reproducible connector and dataset card. Preserve record identity, channels, time axes, units, provenance, and supported annotations. Keep labels and reference answers out of model inputs. Verify that reading the converted version reproduces the selected original values.

**Result:** a reusable dataset contribution and a model-independent data pipeline. Connector development follows the current [TimeNet contract](https://docs.timenet.ai/connectors.html).

### Milestone 3 — Run the ordinary pretrained model

Connect OpenTSLM to the application using a bounded number of real channels and timesteps. Keep model weights fixed. Ask observation and comparison questions first, record the unedited model outputs, and measure inference time and memory use.

**Result:** an unadapted baseline and evidence of where pretrained reasoning helps or fails.

### Milestone 4 — Test the baseline before changing the model

Compare the pretrained model with simple detectors and a summary-based explanation baseline on development data. Check missed events, false alarms, wrong devices, incorrect timing, unsupported numeric claims, and excessive certainty. Use these findings to choose the training tasks.

**Result:** an evaluation harness, a baseline scorecard, and a prioritized error list. The final test set remains locked.

### Milestone 5 — Build trustworthy supervised examples

Construct questions and reference answers from training partitions only. Use source labels for the tasks they actually describe, independently measured facts for descriptive QA, and controlled interventions for verified mechanism labels. Include normal phase changes, missing channels, and cases where no cause can be established.

**Result:** a versioned instruction dataset with label provenance and an independently reviewed evaluation rubric.

### Milestone 6 — Fine-tune in small stages

First overfit a tiny training batch to validate the input path, loss, masking, and checkpoint reload. Then train a modest adapter or other supported parameter subset on a small supervised corpus. Expand only if validation improves within the compute allowance.

**Result:** one reproducible domain-adapted checkpoint, selected using validation results.

### Milestone 7 — Measure improvement and generalization

Evaluate the frozen baseline and selected fine-tuned model on the same locked examples. Report anomaly metrics and explanation quality separately, with breakdowns by label source and unseen workload. Test whether the model uses the actual signals by removing or mismatching them in a controlled ablation.

**Result:** a defensible statement about what adaptation improved, where it did not help, and how much uncertainty remains.

### Milestone 8 — Deliver the demo and challenge materials

Integrate the selected model, show measured supporting evidence, and include representative successes and failures. Package setup instructions, the dataset connector PR, model artifacts where redistribution is permitted, and a short demo. The team must also prepare the required public posts and submission links. [Challenge submission requirements](https://challenge.timenet.ai/).

**Result:** a reviewable project with a working demonstration and reproducible evaluation.

### Milestone 9 — Extend after the core result is secure

Consider a larger Reveal subset, the separate Marconi100 benchmark, richer controlled interventions, or Alibaba context analysis. Multi-GPU peer diagnosis requires matched devices and enough actual multi-device runs; a single-GPU demo can still investigate an individual run.

**Result:** additional evidence or coverage without making the core submission depend on three complete datasets.

## 5. Scope, compute, and success

The core deliverable is one working telemetry application, one TimeNet dataset contribution, one pretrained baseline, one supervised adaptation, and a held-out comparison. The second public dataset and broader deployment are extensions.

The team has **$500 in Nebius credits**. We will plan for **80 H100 GPU-hours**, rather than spend the whole allocation on a nominal 100-hour run. At a conservative planning rate of $5/GPU-hour, that leaves $100 for other charges and reserve. The public on-demand H100 rate checked today is $4.50/GPU-hour; actual instance availability, preset size, and credit terms must be checked before provisioning. [Nebius pricing](https://nebius.com/prices).

Success means that a reviewer can reproduce the dataset preparation, compare the original and adapted model, inspect the evidence for individual answers, and understand the limits of our claims. Improved scores are a research objective; if fine-tuning does not improve the model, we will report that outcome and demonstrate the most reliable available system.
