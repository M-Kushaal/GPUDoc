# Dr. GPU: implementation and experiment plan

We are building **Dr. GPU**, a diagnostic assistant that analyzes GPU and host telemetry, localizes unusual behavior, and explains possible performance bottlenecks using inspectable evidence. We will first build a small working application, run a pretrained OpenTSLM model on a limited dataset, test that baseline, and then perform supervised fine-tuning and a held-out comparison.

This plan expands [idea_enhanced.md](idea_enhanced.md) and the original proposal in `start_docs/idea.txt`. Both existing source files are preserved. Dataset sizes, the challenge page, and cited technical documentation were checked on **19 November 2026**. Counts, budgets, and quality thresholds marked as targets are proposed experiment settings, not achieved results.

## 1. Datasets and how much data we actually need

| Source | Published download/storage size | What it contains | Initial selection and use |
| --- | --- | --- | --- |
| Reveal | **4.5 GB** original GPU ZIP; **21.6 GB** displayed for the broader Hugging Face repository | GPU and host telemetry, workload/run metadata; documentation reports **100 ms** sampling | Primary dataset. Select **3–5 workload families** and about **10–20 complete runs**, subject to actual coverage; begin with 4–8 usable channels |
| Marconi100, record 7541722 | **24.8 GB** across rack archives; `0.tar`: **269.8 MB**, `1.tar`: **509.1 MB** | Per-node Parquet files, **15-minute** mean/std/min/max aggregates, and Nagios anomaly labels | Optional independent anomaly benchmark. Inspect `0.tar`, then choose 5–10 nodes with suitable event coverage |
| Alibaba GPU Cluster Trace 2020 | Approximately **1.4 GB** for all seven archives, calculated from the README's rounded shell sizes | Job, task, worker, machine, and resource-context tables | Optional context analysis. Main telemetry tables contain lifetime averages, so do not use them as high-resolution incident traces |
| Our controlled captures | No existing size; allocate **up to 1–2 GB initially** | Matched healthy/intervention runs, intervention times, telemetry, and throughput or step time | Small source of independently known performance changes if public causal labels are insufficient |

References: [Reveal archive](https://zenodo.org/records/17470313), [Reveal card](https://huggingface.co/datasets/subsetchen/RevealTelemetryDatasetforMLInfraProfilingAnomalyDetection), [Reveal repository size](https://huggingface.co/datasets/subsetchen/RevealTelemetryDatasetforMLInfraProfilingAnomalyDetection/tree/main), [Marconi100](https://zenodo.org/records/7541722), [Alibaba files and schemas](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020).

The Alibaba archive sizes are `53M`, `663M`, `60M`, `198M`, `32K`, `388M`, and `34M` as listed upstream. Their sum is about 1,396 MiB if those units are interpreted as binary shell units, or about 1.46 decimal GB. This is an approximate compressed size; decompressed CSV storage must be measured. [Publisher's size listing](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020#2-data-files-in-the-trace).

The initial **processed** Reveal selection should target **50–250 MB**, but this is a planning cap rather than a verified size. Selecting a few records from a monolithic ZIP may still require downloading the entire 4.5 GB archive. We will inspect archive layout before choosing the download path. The Hugging Face repository total is not a required download and is not the decompressed size of the GPU ZIP.

### Dataset decisions

1. **Use Reveal for the first end-to-end model experiment.** Audit actual GPU channels and label files before selecting tasks. Preserve automatically generated label provenance and do not treat those labels as verified physical causes.
2. **Keep Marconi100 separate.** Its labels concern node/system anomalies; its temporal resolution supports a different benchmark. Do not transfer device-level targets or second-scale timing thresholds to this release.
3. **Defer Alibaba ingestion.** It becomes useful if we add contextual utilization questions. Repeating an instance average across timestamps would create artificial temporal evidence, so it is excluded from the core temporal benchmark.
4. **Measure missing quantities rather than assume they exist.** Temperature, clocks, power, throughput, and per-GPU identity are candidate fields. A task requiring an unavailable field is removed or explicitly answered as unsupported.
5. **Inspect rights before publishing derived data.** Pin source versions and record attribution and redistribution terms. Reveal's Hugging Face card declares CC BY 4.0; verify the exact selected release and the terms for other sources. Publish a reproducible connector rather than raw archives where appropriate.

### Working-set sizes

| Stage | Proposed amount | Why this is enough initially |
| --- | --- | --- |
| Application fixture | 1–3 short recordings | Exercises plotting, interval selection, and the report interface |
| Model smoke test | 20–50 development questions | Checks model input compatibility and catches obvious output failures |
| Pretrained baseline | 100–200 development windows plus multiple questions | Establishes recurring errors before training |
| SFT pilot | 500–1,000 training QA examples | Tests adaptation without committing to a large corpus |
| Main SFT | 2,000–5,000 reviewed/generated-and-validated QA examples, if justified | Adds coverage after the pilot; repeated questions do not count as independent incidents |
| Locked evaluation | Target 150–300 windows from at least 20 independent runs, and at least 30 independent events where available | Supports paired comparison; reduce claims and report actual counts if the sources cannot support this |

The initial 10–20-run selection is for development. Additional whole runs must be selected before freezing validation and test partitions. Do not manufacture evaluation independence by taking hundreds of overlapping windows from a few runs.

## 2. Core scope and system design

The first supported tasks are: describe a measured change, locate an anomalous interval, compare genuinely comparable devices or runs, and propose evidence-backed checks. A cause label is evaluated only on examples with independently verified mechanisms. Normal phase changes, incomplete telemetry, and ambiguous cases are first-class examples.

The initial application will use a small Python UI, such as Streamlit with Plotly, plus separable data, model, and evaluation modules. This is a proposed implementation choice; the application is not built as part of writing this plan. Data preparation stays on CPU. Training and model inference use Nebius only when ready.

```mermaid
flowchart LR
    R[Raw files and capture logs] --> V[Schema and quality checks]
    V --> T[Versioned TimeNet dataset]
    T --> W[Window and channel adapter]
    W --> M[Pretrained or adapted OpenTSLM]
    W --> E[Measured evidence]
    M --> C[Schema and evidence checks]
    E --> C
    C --> U[Application report and plots]
    C --> Q[Evaluation harness]
```

The proposed report contract contains `status`, affected `entity_ids`, `interval`, `findings`, `evidence_refs`, `hypotheses`, `next_checks`, and `limitations`. Evidence references point to computed facts with signal, timestamp range, value, and unit. Keep the model's raw answer alongside the validated report. If a claim cannot be supported, expose the limitation; do not silently replace a wrong model answer and score the replacement as a model success.

Use qualitative certainty initially. Numeric probabilities should be shown only if a distinct scoring method has been calibrated on validation data. An incomplete trace should not produce a confident “healthy” result.

## 3. Milestones and completion gates

### Milestone 0 — Fix the task, source selection, and evaluation contract

**When:** first 2–3 team hours on 19 November. **Compute:** CPU only. **Lead:** data/evaluation owner.

1. Inventory the original proposal and current challenge requirements. Treat OpenTSLM as the intended temporal language model; “OpenLSTM” is not the organizer's model name.
2. Inspect file listings, metadata, representative headers, label generation, and available identities. Record exact source revisions and checksums where supplied.
3. Choose one answerable first task and write the report contract. Limit the initial signal set to 4–8 channels, expanding toward 8–12 only after profiling.
4. Identify healthy controls, normal phase transitions, anomalies, and ambiguous examples. “No recorded anomaly label” does not automatically mean verified normal behavior.
5. Draft split manifests based on complete runs and workload groups. Identify extra runs needed for independent evaluation before window generation.
6. Check checkpoint access, source licenses, and the actual Nebius preset and credit eligibility without starting a long-lived GPU instance.

**Deliverables:** source inventory, task specification, draft split policy, and a list of unsupported questions.

**Completion gate:** we can identify real files that support the first task. If labels are too weak for cause prediction, retain descriptive/anomaly tasks and schedule controlled supervision in Milestone 5.

### Milestone 1 — Build the basic application with tiny data

**When:** 19 November, approximately 3–5 team hours. **Compute:** CPU only. **Lead:** application owner.

1. Load one small actual recording. Use a deterministic synthetic fixture while downloading or parsing the real source, with its origin visibly labeled.
2. Add run/device selection, synchronized plots, an interval selector, and channel availability indicators.
3. Implement measured summaries: missingness, median/range, pre/post change, and a peer deviation only when a valid peer group exists.
4. Add a question field and report panel populated by the deterministic baseline. Label this execution path accurately.
5. Make unavailable signals, empty intervals, and timestamp gaps produce useful reports instead of fabricated values or crashes.
6. Save one example input/report pair to establish a stable interface for the model integration.

**Deliverable:** an application that can load a tiny trace and produce an inspectable report.

**Completion gate:** a teammate can reproduce the workflow and trace every numeric statement to the selected data. Training is not required for this milestone.

### Milestone 2 — Prepare the small dataset and TimeNet connector

**When:** 19–20 November; can overlap application work. **Compute:** CPU only. **Lead:** data owner.

1. Implement selective, cached downloading with source pins and checksums. Start with a small manifest; avoid loading full archives into a dataframe.
2. Parse timestamps and units explicitly. Preserve original cadence and origin, including relative or anonymized time. Record missing samples, resets, and invalid values.
3. For Reveal, initially compare native cadence with a **1-second** aggregate where useful. Preserve raw values and aggregation metadata; do not erase short events without checking the effect.
4. Define windows of **128–512 steps** as starting configurations, not universal settings. Set real duration from cadence. Marconi100 needs its own duration and channel treatment.
5. Fit scaling on training data only. Preserve units and magnitude information for questions about absolute values; keep an availability mask or omit unsupported channels according to the model adapter's verified capabilities.
6. Implement a connector using the pinned TimeNet `BaseConnector` contract, a dataset card, and stored task splits. Use `Record` for a recording and `Source`/`Signal` for its entities/channels as supported by that version. Map labels and QA targets to annotations/tasks without making them input context. [Connector guide](https://docs.timenet.ai/connectors.html), [annotation and target semantics](https://docs.timenet.ai/data-model/annotations.html).
7. Round-trip a small conversion and compare timestamps, shapes, selected numeric values, units, and label spans. Check that task inputs contain no reference answers or diagnosis metadata. Sanitize filenames and IDs that reveal conditions; keep intervention names, schedules, and collection logs available to evaluators but out of model inputs.
8. Prepare a contribution branch/patch with the connector, card, and required upstream checks. Record its future PR URL for submission; merging is not a prerequisite stated on the challenge page.

**Deliverables:** a pinned small TimeNet version, conversion instructions, split manifest, data quality report, and contribution-ready connector.

**Completion gate:** application and model loaders can read the same converted records with preserved values and no target leakage. TimeNet is the data layer; it does not perform model training. Its format is pre-release, so pin the revision. [TimeNet architecture overview](https://github.com/OpenTSLM/TimeNet).

For large versions, use the documented lazy reader and bounded reads rather than materializing everything with `load()`. This avoids making full-dataset RAM a prerequisite. [TimeNet loading behavior](https://docs.timenet.ai/get-started.html).

### Milestone 3 — Integrate and run pretrained OpenTSLM

**When:** 20 November morning. **Compute ceiling:** 4 GPU-hours for setup plus 8 for baseline inference. **Lead:** modeling owner.

1. Pin Python, PyTorch/CUDA, OpenTSLM, checkpoint revision, and model license. Start with `OpenTSLM/llama-3.2-1b-tsqa-sp`, which appears in the upstream quickstart. Confirm access before provisioning. [Published inference path](https://github.com/OpenTSLM/OpenTSLM#-quickstart-with-pretrained-models-on-huggingface).
2. Run the upstream minimal inference example, then adapt one of our windows to the actual required input format and patch sizing.
3. Profile channels, timesteps, resulting model input length, generation length, peak memory, and latency. More channels increase encoder/context cost; do not assume arbitrary telemetry fits.
4. Start with 20–50 development questions, then scale to the planned baseline set. Use fixed decoding, prompts, channel descriptions, and preprocessing.
5. Run two disclosed conditions: **signals plus metadata**, and **signals plus metadata plus measured evidence summaries**. Use the same conditions later for the adapted model.
6. Connect the working inference adapter to the UI. Store raw outputs, validation failures, configuration, and timing.

**Deliverables:** pretrained model adapter, inference logs, resource profile, and baseline reports.

**Completion gate:** numeric signals actually reach the temporal encoder and outputs are reproducible. Generic LLM answers to textual summaries may be a comparison baseline, but do not count as the temporal-model integration.

### Milestone 4 — Evaluate the baseline and select the training targets

**When:** 20 November, before SFT. **Compute:** shares the baseline inference allowance. **Lead:** evaluation owner.

1. Run a robust numeric detector, such as rolling median/MAD or a change detector, and an evidence-template explanation baseline. Tune thresholds on validation data.
2. Score the frozen OpenTSLM using the protocol in Section 4. Use the same selected channels, reference labels, and evidence budget for comparable conditions.
3. Inspect at least 30 development cases covering normal behavior, anomalies, normal phase transitions, incomplete traces, and wrong-hypothesis examples.
4. Separate detection failures from explanation failures. Identify whether errors come from preprocessing, context limits, weak labels, temporal understanding, or report formatting.
5. Freeze the training task mix and selection criterion. Lock the final test manifest before expanding instructions; keep test answers out of teacher prompts and development notebooks.

**Deliverables:** development scorecard, error analysis, and SFT task specification.

**Completion gate:** we know what SFT is meant to improve and have an independent way to measure it. A near-zero or poor baseline is still reportable; investigate broken inputs before training.

### Milestone 5 — Create supervised telemetry questions and answers

**When:** 20–21 November. **Compute ceiling:** 8 GPU-hours for controlled captures; other work on CPU. **Leads:** data and evaluation owners.

1. Assign every target a provenance category: verified source label, controlled intervention, expert-reviewed observation/hypothesis, weak heuristic, or synthetic signal transformation.
2. Use deterministic calculations to generate descriptive questions, including trend, relative change, interval, and entity comparisons. Keep numerical answers grounded in those calculations.
3. Where needed, collect healthy and perturbed runs of a small repeatable workload. Start with **intentional input delay** and **host-side preprocessing pressure**, varying intensity and seed. Log the intervention window, training step time, utilization, available power/clocks, and host measurements. Begin with two distinct workload families and repeated controls; if that is infeasible, limit claims to the collected workload.
4. Add a power-limit experiment only if the runtime exposes the capability. An applied limit is the known intervention; measure its actual effect before labeling the run a slowdown. Network stalls, true thermal throttling, and distributed stragglers remain extensions unless measured and independently verified.
5. Randomize intervention order, repeat healthy controls, and separate collection from model training. Define degradation relative to repeated control throughput with a threshold fixed on development data; discard ineffective interventions from positive examples.
6. Create multiple concise question types per training recording: description, localization, mechanism where verified, alternative hypotheses, and follow-up checks. Include insufficient-evidence answers and normal phase transitions.
7. If a teacher model drafts language, supply only permitted training facts and validate every target; do not use teacher output as independent truth. No paid external API is assumed in this budget.
8. Review 50–100 pilot examples and build the 500–1,000-example SFT pilot. Expand to 2,000–5,000 only if diversity and validation justify it. Keep verified, weak, and synthetic supervision distinguishable in sampling and reports.

**Deliverable:** versioned SFT examples with source/run links, split inheritance, target evidence, label provenance, and a separate human-reviewed evaluation set.

**Completion gate:** no question or transformed trace crosses the split of its parent recording; root-cause answers have independent support. If strong mechanism labels remain scarce, train descriptive/localization tasks and uncertainty behavior without claiming causal supervision.

### Milestone 6 — Run supervised fine-tuning in bounded stages

**When:** 21 November. **Compute ceiling:** 6 GPU-hours for training smoke tests, 24 for main training, and 10 for limited comparisons. **Lead:** modeling owner.

1. Inspect the checkpoint's supported training recipe. Choose a small trainable subset, such as the temporal encoder/projector with a frozen language backbone. Use LoRA on selected language layers only after confirming compatibility, saved parameter coverage, and generation after reload.
2. Overfit 16–32 training examples. Inspect finite loss, expected gradients, supervised token masking, and whether weights change. Reload the checkpoint and repeat generation before starting the main run.
3. Train the pilot using a candidate effective batch size of 16–32 and 1–3 epochs, adjusted to measured sequence length and memory. Candidate learning rates are around `1e-4` for newly trained projection/adapter parameters and `1e-5` for unfrozen pretrained parameters; verify against the upstream recipe and validation behavior.
4. Use mixed precision where supported, gradient accumulation, bounded context/output length, checkpointing, and early stopping. Compute loss on target answers rather than treating prompt padding as targets.
5. Compare the pilot to the frozen model on validation data. If it improves, run the main corpus. If it fails, first inspect label quality and temporal input handling; make at most one targeted configuration correction before reassessing the budget.
6. Keep the comparison set small: pretrained, evidence-template baseline, selected SFT, and one ablation of evidence summaries or trainable modules. A conventional LSTM detector is optional if it addresses a specific numeric question; it does not replace TSLM adaptation.
7. Select a single checkpoint using the predefined validation criterion. Archive dataset/split hashes, seed, optimizer settings, changed parameter names, checkpoints, throughput, and costs.

**Deliverables:** adapted model artifacts, training configuration, validation curves, and checkpoint selection record.

**Completion gate:** the adapted checkpoint reloads and has been assessed against the original model. A validation improvement is the target, not a promised result. If it does not improve, retain the experiment and explain the outcome.

### Milestone 7 — Freeze the system and run the held-out evaluation

**When:** 22 November morning. **Compute ceiling:** 8 GPU-hours. **Lead:** evaluation owner.

1. Freeze prompts, preprocessing, evidence calculations, detector thresholds, output parsing, and checkpoint before opening test results.
2. Evaluate all retained systems on the same test records. Test raw model outputs and the complete validated application separately.
3. Report results by dataset, label provenance, workload, and task. Include an unseen-workload split where enough families exist; report unseen-device performance only if distinct devices support it.
4. Perform a bounded temporal-input ablation: omit or deliberately mismatch traces while holding prompts and metadata fixed. This checks whether scores rely only on textual context or dataset shortcuts.
5. Review representative successes and failures using a rubric blinded to system identity where practical. Keep final-test errors out of further tuning; any later iteration requires a new untouched test set.

**Deliverables:** machine-readable metrics, comparison table, uncertainty intervals, annotated examples, and limitations.

**Completion gate:** every headline claim has a supporting metric or inspected example and a stated evaluation scope. Report no improvement if that is what the results show.

### Milestone 8 — Finish the demo, reproducibility package, and submission

**When:** 22 November afternoon, with submission buffer. **Compute ceiling:** 4 GPU-hours. **Leads:** application/showcase owner and team.

1. Integrate the selected model with plots and evidence references. Include one informative failure or abstention example alongside successful cases.
2. Provide reproducible setup, a tiny permitted fixture, data-building instructions, inference/training/evaluation entry points, pinned versions, and an experiment ledger. Publish model adapters only if their terms permit it.
3. Show the measured pretrained-versus-SFT comparison and explain which data and functionality were added during the hackathon.
4. Finalize the TimeNet dataset connector PR and collect its link. A custom preprocessing script alone is not the planned dataset contribution.
5. Prepare the pitch/demo link and repository link. The team must complete the official public-post and form requirements listed in Section 7.
6. Record a short demo and save a clearly labeled replay as a fallback. Never present cached answers as a live inference measurement.

**Deliverable:** a complete submission package and a demonstrable application.

**Completion gate:** a teammate can follow the instructions, open every required link, and reproduce the small-data inference path.

### Milestone 9 — Extensions after the core package is secure

Prioritize one extension based on remaining time and observed failures: expand Reveal coverage, run the separate Marconi100 benchmark, collect more verified interventions, or add Alibaba context questions. Live agents, remediation, multi-node instrumentation, larger language backbones, and extensive hyperparameter searches are outside the initial commitment.

## 4. Evaluation protocol

### Split rules

For the in-domain experiment, target approximately **70/15/15 train/validation/test by independent recording groups**, adjusting to actual class and workload coverage. Preserve an official split if one exists and is appropriate. Use a separately defined leave-workload-family-out test to support an unseen-workload claim; random run splitting alone does not establish that claim.

Keep overlapping windows, repeated questions, duplicated signals, synthetic edits, and replicas of the same source run in one partition. Group repeated workload configurations together when they would otherwise create near-duplicate train/test recordings. If a long source must be split chronologically, embargo at least the maximum input window plus any target horizon and verify that no event crosses the boundary. Fit normalization and thresholds using training/development data only.

For controlled captures, reserve workload configurations and independent collection runs, not just new random questions. For Marconi100, distinguish chronological generalization on known nodes from held-out-node generalization and respect the 15-minute resolution. Compare peers only when workload phase, hardware, and observation interval are meaningfully matched.

### Metrics and proposed gates

| Capability | What to report | Proposed validation target |
| --- | --- | --- |
| Anomaly detection | AUPRC with prevalence, precision/recall at a validation-fixed threshold, and event recall; AUROC secondary | Improve AUPRC over a simple detector or clearly explain the tradeoff |
| Interval localization | Interval IoU, onset error, and event precision/recall; no optimistic point adjustment | Match events one-to-one using a predeclared overlap rule; timing tolerance depends on cadence |
| Entity localization | Top-1/top-k affected-entity accuracy when reference identities exist | Report only on the eligible subset |
| Verified mechanism labels | Macro-F1 and confusion matrix on independent controlled/source-verified cases | Treat as a separate task from weak anomaly labels |
| Evidence correctness | Fraction of checkable claims with correct signal, interval, direction, number, and unit | At least **90%** correct checkable claims on reviewed validation cases |
| Unsupported explanations | Unsupported causal/numeric claims per answer and fraction of answers containing any | At most **5%** of reviewed validation answers contain an unsupported causal claim |
| Structured output | Parse success and required-field completeness, including failed generations | At least **95%** schema-valid on development data |
| Uncertainty behavior | Answer coverage versus selective error; false reassurance on incomplete traces | Lower error as the system abstains; report the coverage cost |
| Performance | Warm p50/p95 latency, peak VRAM, cold start, and cost per report at declared input size | Aim for **p95 under 20 seconds** on one H100; measured outcome determines the demo claim |

These are prospective targets. They should not be used to hide poor test performance or exclude failed outputs. Favor factuality and useful coverage over an apparently fluent explanation.

The checkpoint selection rule is: among validation candidates meeting the factuality/schema gates, maximize the predefined main-task metric; use a blinded explanation rubric as a tiebreaker. If no checkpoint meets the gates, report that and choose the safest validated application path for the demo while retaining the SFT result in the experiment table.

Use a fixed expert rubric for evidence fidelity, appropriate uncertainty, and usefulness of next checks. Have two team members independently score a small common subset when possible, then report disagreement. An LLM judge can supplement this review, not supply the sole ground truth. Bootstrap comparisons over independent runs/events rather than questions, and show sample/event counts with each score. If event counts are too small, describe the findings as exploratory.

## 5. Nebius compute and cost plan

The available budget is **$500**. The public Nebius page currently lists **H100 on-demand at $4.50/GPU-hour**. Use **$5/GPU-hour as a conservative planning assumption**, then verify the actual billable preset, eligible credit services, taxes if applicable, and region before provisioning. Spot rates are dynamic, so the core plan does not depend on a quoted minimum. [Nebius official pricing](https://nebius.com/prices).

| Work | H100 GPU-hour ceiling | Cost at the planning rate |
| --- | ---: | ---: |
| Environment/model setup and profiling | 4 | $20 |
| Pretrained baseline inference | 8 | $40 |
| Controlled telemetry collection | 8 | $40 |
| Training smoke test and pilot | 6 | $30 |
| Main supervised training | 24 | $120 |
| Limited comparisons and validation reruns | 10 | $50 |
| Frozen final evaluation | 8 | $40 |
| Demo integration/inference | 4 | $20 |
| GPU contingency | 8 | $40 |
| **Total GPU envelope** | **80** | **$400** |
| Separate storage, CPU preparation, and other billable services reserve | — | **$60** |
| Uncommitted budget reserve | — | **$40** |
| **Total budget cap** | — | **$500** |

These are ceilings, not instructions to consume the allocation. At $4.50, 80 GPU-hours cost $360 before other charges. The user's rough estimate of 100 hours is plausible for GPU rental alone, but allocating all 100 hours would leave less room for the rest of the project.

Track **GPU-hours = number of billed GPUs × elapsed instance hours**. An eight-GPU preset consumes 80 GPU-hours in ten wall-clock hours. Prefer a single-GPU preset if available; if only a larger preset is offered, recompute cost and fit the same dollar cap before starting it.

Pre-download permitted data and model weights on CPU, then attach prepared storage. Shut down idle GPU instances, save checkpoint/optimizer state for interrupted runs, and measure training examples per second during the pilot. Estimate main-run duration from measured throughput and actual epoch size. Trim training and ablations if the projected run exceeds its allowance. Keep a cost ledger and use 50%, 75%, and 90% budget alerts; unused credit does not justify an unneeded experiment.

## 6. Calendar and team ownership

The schedule assumes work begins on **19 November 2026** and targets Round 1. The official cutoff is **22 November, 23:59 PST (UTC−8)**, which is **23 November, 07:59 UTC / 08:59 Europe/Berlin (CET)**. Aim to submit by **22 November, 18:00 UTC / 19:00 CET** to leave a substantial buffer. [Official dates](https://challenge.timenet.ai/).

| Date | Main outcome | Work that can proceed alongside it |
| --- | --- | --- |
| 19 Nov | Milestones 0–1: narrow task and functioning small-data application | Dataset audit, connector scaffold, access checks, evaluation contract |
| 20 Nov | Milestones 2–4: converted data, pretrained inference, baseline scorecard | QA curation and short controlled captures once the protocol is fixed |
| 21 Nov | Milestones 5–6: reviewed pilot, bounded SFT, checkpoint selection | Demo polish, TimeNet contribution preparation, documentation |
| 22 Nov morning | Milestone 7: frozen comparison and failure analysis | Submission links, demo recording, reproducibility check |
| 22 Nov afternoon | Milestone 8: complete package and early submission | Extensions only if they do not jeopardize the core package |

For four people, assign data/TimeNet, modeling/compute, evaluation/supervision, and application/showcase. For two people, combine data with evaluation and modeling with the application. These are team workstreams, not assumptions that every milestone takes a full day. GPU-hour ceilings are aggregate compute allocations; the single-GPU critical path must also fit the remaining calendar.

If baseline inference is still broken by the end of 20 November, freeze extensions and fix input compatibility first. If the main SFT run is not validated by the end of 21 November, stop large runs and complete the evaluation of the pilot. Keep one reliable end-to-end model demonstration and the TimeNet contribution ahead of added dataset breadth.

## 7. Challenge deliverables and handoff

The current challenge asks teams to onboard a dataset in TimeNet format and train or fine-tune a temporal model. Submission materials include a **dataset PR link**, **project showcase link**, **public X and LinkedIn posts with available engagement-metric screenshots**, a **Discord project post**, and the **completed submission form**; the project repository link is optional in the form but part of our planned reproducibility package. Everyone must register, and teams have 2–4 members. [Challenge FAQ and submission instructions](https://challenge.timenet.ai/).

The team checklist is:

- [ ] Every team member registered; submission requirements rechecked before the cutoff.
- [ ] Small-data application and deterministic evidence path work.
- [ ] Pinned TimeNet connector, dataset card, verification results, and PR link prepared.
- [ ] Frozen pretrained baseline and at least one supervised adaptation run recorded.
- [ ] Same held-out comparison completed, including failures and actual sample counts.
- [ ] Data/model terms, attribution, provenance, and reproducible setup included.
- [ ] Demo/pitch and project links accessible; cached examples labeled.
- [ ] Team publishes the required X, LinkedIn, and Discord materials and collects screenshots.
- [ ] Submission form completed before the deadline; GPU resources stopped after use.

The core project remains useful if adaptation yields no gain: deliver the application, contribution, baseline, adapted-model experiment, and honest evaluation. Broader datasets and stronger causal claims must be supported by additional evidence, rather than added to the pitch ahead of the measurements.
