# Supervised fine-tuning plan for Dr. GPU

Use Reveal GPU traces to teach OpenTSLM to answer questions about **measured behavior in a recorded window**. The pilot should cover five tasks: measuring changes, locating events, comparing devices, finding substantial preceding changes, and recommending follow-up checks. Keep the original slowdown question deferred until we have application performance measurements.

TimeNet is the dataset and export layer. OpenTSLM is the model we fine-tune. Start with one backbone on Nebius after comparing the frozen Llama 3.2 1B and Gemma 3 1B checkpoints on the same Reveal validation examples.

## 1. Build the dataset

1. Select roughly 12–20 longer Reveal GPU recordings across at least five workload families if available. This is an initial target. The existing small sample checks the loader and column names. Use complete recordings, or preserve the original timestamps and recording IDs for excerpts.
2. Inventory workload, run, host, device, timestamp range, available metrics and missingness. Link host files from the same execution under one run ID. Verify that allocated devices are comparable before creating peer examples. An index such as GPU 0 identifies a device within its host.
3. Start with GPU utilization, one consistent GPU power field, GPU temperature, memory used and optionally SM clock. For timeline questions, add host CPU utilization and one network or storage signal with a documented meaning. Preserve units. Check whether each counter is cumulative or already a per-interval delta before deriving rates. Keep the timestamp as the time axis. If readings are missing, preserve their validity separately from numeric zero.
4. Split **before** slicing or generating questions. Group by workload family for an unseen-workload evaluation. If families are scarce, group by complete execution, including all hosts, GPUs and excerpts from that execution. With five families, a pilot could use three for training, one for validation and one for testing. Report the number of independent groups. Fit channel scales and choose thresholds using training data, then select settings on validation and freeze them before opening the test split.
5. Start with contiguous 64-sample windows at nominal 100 ms cadence. That spans about 6.3 seconds from first to last sample. Try longer windows for recurrence if enough complete data exists. Sample both event and quiet windows. Avoid many nearly identical overlapping examples. Keep every derived example with the source execution’s split.

Store one record per question with the split, workload group, run and device IDs, original window timestamps, channel names and units, sample values and validity, question, structured reference, answer text, and how the reference was obtained. Keep the reference fields out of inference prompts. Track whether the label came from a rule, a synthetic edit, or a human review. Preserve both physical values and the values sent to the temporal encoder.

## 2. Create references for the selected tasks

The numbers below illustrate the labeling rules. Tune example thresholds on the training data, record any changes, and apply the frozen rules to validation and test. These tasks refer to the selected Reveal-compatible questions. The IDs in the table point to the operator questions in [idea_enhanced.md](idea_enhanced.md#questions-an-operator-can-ask).

| Task | Source question | How to make the reference |
| --- | --- | --- |
| **1. What changed and by how much?** | Original Q1 | Split the window at the query time, or at the midpoint if no time is given. Calculate the median on each side for each selected channel. Record direction, before/after values, signed change and unit. Start with deadbands of 5 percentage points for utilization, 5 W for power and 2 °C for temperature. A utilization change from 30% to 80% is +50 percentage points. Include stable examples. Compare change magnitudes within a common unit or use the ratio to each channel's deadband to rank different units. |
| **2. When did the event start, how long did it last, and did it recur?** | Original Q2 | Define an observable event such as GPU utilization at least 20 percentage points below a valid pre-event baseline for at least five consecutive samples. Record half-open sample intervals, time offsets, duration and event count within the visible window. At 100 ms, samples `[12, 17)` cover 0.5 s. Mark intervals cut off at a window edge and never bridge a gap. Include confirmed quiet windows and examples with insufficient coverage. Call this a rule-defined utilization dip. |
| **3. Which GPU changed most for each feature?** | Original Q4 | Align comparable GPUs on the same timestamps. For each selected metric and GPU, subtract the first-half median from the second-half median. Use Q1's metric-specific thresholds. If neither absolute delta exceeds the threshold, say neither changed substantially. Otherwise name the GPU with the largest absolute delta and give its signed change and unit. Report ties and mark incomplete comparisons as insufficient evidence. Generate one target sentence per metric. |
| **4. What changed before utilization dropped?** | Adapted from original Q6 | Anchor on a rule-defined utilization drop. Check every configured feature with enough valid readings in a fixed interval before that anchor. Apply a per-feature magnitude threshold and persistence rule, then output only features that qualify, with direction, amount and onset relative to the drop. If none qualify, report no substantial preceding changes among the features checked. |
| **6. What should I check next?** | Original Q15 | Match verified measurements to a reviewed catalog of diagnostic checks. Train the model to select applicable check IDs and cite the measurements that made them relevant. Include an insufficient-evidence option and acceptable alternative checks. |

**Defer original Q5, “How much slower is this run than a healthy run?”** The sampled Reveal schema has no verified step-time or throughput measurement. A future capture needs timestamped steps or throughput and a matched healthy execution with the same workload and configuration. For throughput, report `100 × (healthy − observed) / healthy` as percent lower throughput. For step time, report `100 × (observed − healthy) / healthy` as percent higher latency. The original Q6 would then use the measured throughput drop as its anchor. Treat warm-up and checkpointing labels as future work until there are reliable phase markers or reviewed matched runs.

**Q5 was removed from the SFT plan.** The remaining questions retain their original task numbers.

### How to build the comparison and follow-up targets

**Q3. Compare GPUs separately for each feature.** Pass both GPUs' aligned waveforms for one feature, with GPU IDs, units and the tolerance. Compute labels from the original readings with Python. For example, if utilization changes by ?18 percentage points on GPU 0 and +4 on GPU 1, the target is ?GPU 0 changed most in utilization, down 18 percentage points.? If temperature changes by +1 ?C on GPU 0 and +4 ?C on GPU 1, GPU 1 wins for temperature. If both power deltas are within ?5 W, the target says neither GPU had a substantial power change. Combine the per-feature answers into an operator summary. Include ties, increases, decreases and quiet features in training. Score the device decision per feature and check any reported delta and unit against the reference.

**Q4. Screen the full configured feature list before the drop.** Build labels by scanning every eligible signal in the same fixed lookback window. Set the comparison interval, magnitude threshold and minimum persistence per feature using training data, then freeze them. For each feature, compare a preceding baseline median with later short-window medians. Mark the onset at the first sustained threshold crossing that occurs before the utilization drop. Record the feature, signed change, unit and lead time. For example, if power fell by 12 W starting 0.4 s before the drop and temperature stayed within tolerance, the target lists power only. Include windows with several qualifying features and windows with none. Feed all eligible waveform inputs, or run a feature at a time and aggregate, so the model cannot infer the qualifying list from what was included. Score both missed changes and extra reported features.

**Q6. Build a catalog of checks with stable IDs.** Start with 10?20 checks that cover the patterns we can observe. Expand toward 50?100 only as additional evidence patterns and reviewed examples justify them. Each entry has an ID, a concrete check, the observations that make it relevant, and the extra evidence it would provide. For example, a utilization drop with a preceding fall in power can justify checking batch delivery or queue depth alongside step timings. A sustained temperature rise with a clock drop can justify checking thermal limit indicators and clock policy. Both are diagnostic checks.

Generate initial Q6 examples by running the measurement rules and matching their verified outputs against the catalog. For each example, save the measurements visible to the model, eligible check IDs, one to three preferred checks, acceptable alternatives and a short evidence-based reason. Have a reviewer confirm or revise the matches. Include cases where no check is supported. At inference, retrieve a short list of applicable catalog entries from the verified measurements and ask the model to select and explain the best one to three. Evaluate selected IDs against the reviewed answers and check whether each reason is supported by the input.

### Example SFT record

| Field | Value |
| --- | --- |
| Model input | A GPU 0 utilization window and the question “How did GPU 0 utilization change between the first and second halves?” |
| Reference facts | First-half median 30%, second-half median 80%, delta +50 percentage points, direction up |
| Target answer | “GPU 0 utilization rose from 30% to 80%, up 50 percentage points.” |
| Label source | Half-window medians with the frozen 5 percentage-point deadband |

Use short structured outputs for the first training pass, such as a direction choice, device ID, or start/end pair. For exact numeric answers, compute the values from the physical readings. A product answer can render those facts directly or give them to a model to summarize. If evaluating whether the temporal model can infer answers from the signal alone, keep the computed facts out of the prompt.

## Kaggle notebook findings

Both checkpoints ran with OpenTSLM 0.1.0, Transformers 5.20.2, and PyTorch 2.11.0 with CUDA 13.0. The notebook used the upstream TSQA Trend prompt for the official examples, synthetic controls, and Reveal signals. These results come from a small smoke test on one Reveal window.

| Check | Llama 3.2 1B, epoch 20 | Gemma 3 1B, epoch 2 |
| --- | --- | --- |
| Eight official TSQA Trend examples | 8/8, zero invalid answers | 0/8, eight invalid answers. Seven were empty and one was prose. |
| Reverse a correctly answered official waveform with the same prompt and statistics | Changed from downward to upward as expected | No correctly answered directional example in this smoke test |
| Synthetic rising and falling ramps | Called both downward. The falling ramp was correct. | Both answers were empty |
| Three Reveal questions | Agreed with one of three half-median references | All three answers were empty |

The notebook initially scored Llama's valid choices against reference strings that still contained an end-of-sequence marker. The corrected scorer extracts the leading choice from both strings. Reusing the official prompt also produced valid Llama choices on Reveal after the custom prompt produced garbled text. The waveform reversal shows that the signal affected Llama's answer in that one example. Llama still missed the clearly rising synthetic ramp.

| GPU 0 signal | First-half → second-half median | Llama answer | Half-median reference |
| --- | --- | --- | --- |
| Utilization | 45.67% → 39.00% | Downward | Down, beyond the 5 percentage-point deadband |
| Power | 124.13 W → 129.48 W | Constant | Up, just beyond the 5 W deadband |
| Temperature | 65.00 °C → 63.00 °C | Downward | Stable, exactly at the inclusive 2 °C boundary |

The upstream prompt asks for the overall shape of the series. The Reveal reference asks whether the difference between two medians crosses a fixed threshold. Treat the 1/3 as agreement under that setup. For the first scored SFT task, ask for the half-median comparison explicitly, give the channel's threshold in the prompt, and specify that the endpoints count as stable. Generate the labels with Python. Build examples from multiple independent Reveal runs and evaluate frozen and fine-tuned Llama on the same held-out runs with the same task prompt.

Use Llama as the starting backbone for the pilot. Its official results support that choice for this setup. Gemma's empty and invalid outputs leave its suitability unresolved, and neither result establishes performance across Reveal workloads.

## 3. Train in stages

1. **Establish frozen baselines.** Run the rising and falling controls and the same Reveal validation questions for both Gemma and Llama. Use the checkpoint's single-series multiple-choice format for the first trend baseline. Then run each proposed task with the same task-specific prompt that you will use for its before/after fine-tuning comparison. Save raw outputs and count invalid responses. A handful of notebook questions is a smoke test. Select the backbone using a broader validation set. If both fail the controls, inspect the input, preprocessing, and checkpoint loading before spending time on training.
2. **Start with a small label audit.** Build approximately 200–500 diverse training examples as a pilot target, subject to usable runs. Include enough examples of each answer class, quiet windows and insufficient-evidence cases. Manually inspect a small sample from each task against a plot or raw readings. Record mislabels and fix the rules before scaling. Start SFT with direction and event localization. Add peer and timeline questions once their data paths pass inspection. Add reviewed follow-up checks last.
3. **Overfit a tiny batch on Nebius.** Use 8–16 audited examples and check that loss falls, the temporal encoder and projector get gradients, and the reloaded checkpoint reproduces predictions. Keep the Gemma or Llama backbone frozen. If this fails, inspect prompt order, target token masking, series padding, and whether checkpoint weights actually load.
4. **Run a small pilot.** Start with the existing training defaults of learning rate `1e-5`, gradient accumulation of 8, and up to two epochs. Save the best validation checkpoint and note its validation loss and per-task results. Scale only the tasks with sound labels and a reproducible pipeline. Consider LoRA when a measured failure remains after the encoder/projector pilot and there is enough reviewed supervision.
5. **Check whether the model uses the signal.** Run the same validation prompts with a reversed trend or a mismatched telemetry window. A model that gives the same answers after the signal changes may be relying on wording or class frequency. Keep this diagnostic distinct from the ordinary held-out evaluation.

Reuse the local prototype's telemetry preparation, training loop, scoring script, and TimeNet exporter. The current preparation path already makes trend labels and can consume reviewed event ranges. The current model loader expects BF16 CUDA. Add task-specific support for peer identity, event timelines and action references before training those tasks. Extend scoring to cover their structured outputs. Use Kaggle for inference and Nebius for the SFT pilot.

### Add rejection fine-tuning after SFT

1. **Supervised fine-tuning (SFT).** Train the pretrained OpenTSLM checkpoint on labeled Reveal examples. The targets teach the task, answer format, and expected behavior. Select the initial SFT checkpoint using validation results.
2. **Rejection fine-tuning (RFT).** Use that checkpoint to sample several candidate answers for each training input. Verify each answer against the saved reference using Python rules. Keep one verified, nonduplicate answer per input for a second round of supervised fine-tuning, using the same answer token loss. If no candidate passes, skip that input for RFT. Generate RFT examples from the training split and use validation to select the second checkpoint.

**How the verifier selects candidates.** Parse a constrained answer format into GPU ID, metric, direction, signed change, and unit where the task requires them. Normalize approved wording such as “rose” and “increased,” and unit aliases such as “pp” and “percentage points.” Compare the parsed fields with the reference computed from the original telemetry. If GPU 0 utilization went from a half-window median of 40% to 45%, “GPU 0 utilization increased by 5 percentage points” passes the amount check. “Increased by 5%,” “decreased by 5 percentage points,” or the same claim about GPU 1 fails. For tasks that classify direction using a threshold, apply the task's boundary rule as well. With Q1's inclusive 5 percentage-point tolerance, the same measured change is classified as stable. Set rounding tolerances in advance and reject unparseable answers, missing required fields, and unsupported extra claims. Word matching helps interpret phrasing. The measurements determine correctness.

Apply the same principle to structured outputs for other tasks. For Q3, check the selected GPU and signed change for every requested feature, including ties and stable cases. For Q4, check that the set contains every qualifying feature and verify amounts and timing against the saved references. For Q6, accept reviewed check IDs and verify any structured evidence cited against the input. Start RFT with targets that the verifier can check reliably. Log acceptance rates and rejection reasons by task and class, since aggressive filtering can drop most examples of a difficult class.

Compare the frozen checkpoint, SFT checkpoint, and SFT + RFT checkpoint on the same held-out runs. Report task scores and invalid answer rates to see whether RFT improves on SFT alone.

## What to adapt from HorizonTSLM

HorizonTSLM uses OpenTSLM with TimeNet and turbine sensor data. Its supervised forecasting labels come from controller alarm logs. Reveal's initial task has a different target: classify measured changes in the visible window. The turbine project provides an example of experiment design and evidence checking. Its reported scores are specific to its data and evaluation. This review inspected the source and committed results at revision `d221b566` without rerunning the training. [Method](https://github.com/Jaseelkt007/HorizonTSLM/blob/d221b5669359c0504fe83b80247de0b678d6929f/docs/method.md) · [Results](https://github.com/Jaseelkt007/HorizonTSLM/blob/d221b5669359c0504fe83b80247de0b678d6929f/docs/results/FINAL_TABLE.md)

1. **Train for a short, scored answer first.** Start with the frozen and fine-tuned Llama SP models answering the same explicit half-median question. Save one prediction per example ID and score both with the same parser. Add an evidence sentence in a later experiment while keeping the answer label and held-out examples fixed.
2. **Verify the evidence independently.** Recompute each quoted value from the source interval, including its GPU ID, unit, and comparison period. Report valid claims, incorrect claims, and claims the checker could not interpret. Prefer structured claims so coverage can be measured directly. HorizonTSLM's checker uses rules for specific sentence patterns. Agreement on checked numbers says little about the rest of an explanation or its causal conclusion. [Claim checker](https://github.com/Jaseelkt007/HorizonTSLM/blob/d221b5669359c0504fe83b80247de0b678d6929f/src/turbine_tslm/eval/faithfulness.py)
3. **Test whether the time series adds value.** If an explanation prompt includes computed statistics, compare it with a text-only baseline that receives the same statistics. Keep numeric answer fields out of prompts for the waveform-only task. Add a reversal or mismatched-window check and report its results separately. For half-median direction, the deterministic baseline is the rule itself. A learned tabular baseline becomes useful when evaluating independent annotations or future outcomes.
4. **Keep evaluation grouped and freeze thresholds before test.** Preserve split and run IDs in the TimeNet export and evaluate the same example IDs across models. HorizonTSLM's paired bootstrap draws individual windows, which can understate uncertainty when windows share a turbine or event. For Reveal, resample whole runs if enough independent runs exist. With few runs, show per-run scores and counts. If we later add incident alarms, select the operating threshold on validation, then report realized recall and false alarms on test. HorizonTSLM's recall at a fixed false-alarm rate calculates the cutoff from the evaluated split's negatives, so interpret it as a benchmark operating point. [Bootstrap script](https://github.com/Jaseelkt007/HorizonTSLM/blob/d221b5669359c0504fe83b80247de0b678d6929f/scripts/bootstrap_ci.py) · [Scoring code](https://github.com/Jaseelkt007/HorizonTSLM/blob/d221b5669359c0504fe83b80247de0b678d6929f/src/turbine_tslm/eval/score.py)

The reported headline model improved recall on the unseen farm at the specified false-alarm rate. XGBoost had higher recall on unseen years at the training farm, and the rich-prompt model before rejection sampling had higher written-decision F1 and subsystem accuracy on the unseen farm. The rich-prompt versus basic-prompt table rows also use different scoring modes. These comparisons do not isolate the benefit of explanations or establish a universal model improvement. For our pilot, keep the smaller SP setup, change one experimental factor at a time, and leave Flamingo, rejection-sampling fine-tuning, and fault forecasting for later work. [Results and scoring notes](https://github.com/Jaseelkt007/HorizonTSLM/blob/d221b5669359c0504fe83b80247de0b678d6929f/docs/results/FINAL_TABLE.md)

## 4. Compare on held-out runs

Run the deterministic measurement pipeline, frozen Gemma, frozen Llama, and the selected SFT model on the same held-out examples. Compare the SFT model directly with its own frozen backbone. For trend questions, also report a simple always-stable baseline. The deterministic rule that creates a reference serves as an answer key for that rule. Its agreement with itself measures reproducibility. For independent evidence of usefulness, manually review a held-out subset and record where the rules fail or the telemetry is ambiguous.

| Task | Reported metrics |
| --- | --- |
| Change | Direction macro F1, absolute error in reported changes by unit, and invalid answer rate |
| Event timing | Event detection precision/recall/F1, start and duration error in seconds for matched events, and interval overlap |
| Affected GPU | Exact device-set accuracy plus counts of false device claims and supported abstentions |
| Precursor ordering | Correct earliest-signal rate and timing error in seconds, treating documented ties as valid |
| Follow-up checks | Reviewer acceptance rate and unsupported causal claim rate |

| Model | Trend macro F1 ↑ | Timing error (s) ↓ | Per-feature GPU accuracy ↑ | Invalid answers ↓ |
| --- | --- | --- | --- | --- |
| Frozen Gemma 3 1B | — | — | — | — |
| Frozen Llama 3.2 1B | — | — | — | — |
| Selected backbone after SFT | — | — | — | — |

Fill the table with actual results. Include the number of runs, workloads and examples behind each score. Report detection and localization together so a model cannot appear good by localizing only easy events. Count invalid outputs as misses and report the rate explicitly. Show examples of correct answers, incorrect answers and justified abstentions. The first milestone is reliable measured answers on held-out Reveal runs, with a clear comparison to the frozen model.
