# Offline two-shift alert replay

Private pilot tool for Python 3.11 or newer. Both CSVs here are **synthetic**. They exercise the arithmetic and contain no BDS observations. The script reads local CSVs and writes local files. It runs neither a detector nor an actuator.

The question is whether review catches more confirmed battery-bearing items before the line's decision deadline at the same calibration budget of false alerts per tonne. Each distinct item gets at most one alert from each policy. This does not measure box localization, batteries per item, physical removals attributable to a policy, or production safety.

## Try the synthetic example

From this directory, run the following commands. Use fresh output names each time. Existing locks and report directories are protected from overwrite.

```text
python -B -m unittest -v
python -B replay.py freeze synthetic_calibration.csv --tonnes 2 --budget 0.5 --sample 2 --seed 19 --out synthetic_lock.json
python -B replay.py score synthetic_lock.json synthetic_holdout.csv --tonnes 2 --out synthetic_results
```

The example permits one false alert on each two-tonne shift. Shift A freezes cutoffs of 0.70 for fast and 0.65 for review. On shift B, fast alerts on 2 of 5 confirmed positives and review on 3 of 5. Review gains B2 and B5 and loses B3 because its decision took 65 ms including 35 ms of queuing against a 50 ms window. Fast exceeds its budget with two confirmed false alerts. Review has one confirmed false alert and one unresolved alert, so its budget status is uncertain.

## Prepare a real comparison

1. Choose two non-overlapping shifts before examining results. Agree on a false-alert budget, the source of actual processed metric tonnes for each complete shift, and the physical definition of an item. Merge repeated frames of one item before export. Include continuous negative stretches, silent items, dropped decisions and unresolved labels. Preserve measured arrival order and load, including bursts and any backlog at shift boundaries.
2. Collect time-aligned traces for both fixed strategies on the same items. The review policy includes its bypass path. Record the decision actually available at the output, including all waits. If review can fall back to a fast decision, log the policy's effective output. Routing, fallback, workload and queue behavior must stay fixed when varying the final alert cutoff. If a cutoff changes routing or load, collect a fresh trace for that policy. This tool cannot infer queueing from isolated inference timings.
3. Keep shift B aside. Run `freeze` with shift A only, using the agreed budget, measured mass, audit sample size and seed. Retain the resulting lock unchanged. Run `score` once with B and its own mass. Keep the same script version. The lock contains calibration IDs, settings, cutoffs and source hashes. It provides a reproducible record. It cannot establish that the second shift was unseen.

### Input contract

Use one UTF-8 CSV per shift. See the two example files for headers. Keep de-identified IDs stable across policies. All times are integer milliseconds on a common clock within each shift.

| Column | Meaning |
|---|---|
| `shift_id`, `item_id` | One distinct shift per file. Every item ID must be unique across both files. Use printable IDs starting with a letter or digit. |
| `label` | Independently confirmed `positive` or `negative`. A blank or `unknown` stays unresolved. Never infer absence from silence. |
| `arrival_ms` | Time the item entered the decision pipeline, before queueing. |
| `deadline_ms` | Actual latest usable decision time for this item, accounting for travel and downstream actuation margins. Must be later than arrival. |
| `fast_score`, `review_score` | Final item-level confidence from 0 to 1, before applying the calibrated alert threshold. Higher means stronger evidence. |
| `fast_ready_ms`, `review_ready_ms` | Time the complete decision reached the output, including queue, compute and transport. An output exactly at deadline qualifies. |
| `fast_queue_ms`, `review_queue_ms` | Total measured waiting duration for each strategy, already included in its elapsed time. The tool never adds this twice. |
| `removed` | Optional observed physical removal under the actual operating process, recorded as `yes`, `no`, `unknown` or blank. Independent of simulated decisions. |

For a missing decision, leave all three fields for that policy blank. The tool counts a timeout. For a completed decision with no battery evidence, supply the measured score and times. Do not substitute a timeout for a true silent result.

### Interpretation

Both policies get the same maximum count, rounded down from budget × tonnes. Calibration maximizes timely alerts on known positives. It treats tied scores as a group, reserves one budget slot per alerted unknown, and chooses the highest cutoff achieving that count. If no positive is feasible the cutoff is null and alerts are disabled. Late results and timeouts never count as alerts. Shift B has no recalibration. Its observed false-alert rates can differ between policies and exceed budget.

- `summary.json` gives timely alerts by label, recall on confirmed positives, deadline misses, and paired changes. The false-alert interval counts confirmed negative alerts at its lower end and adds all unresolved alerts at its upper end. This is a label-uncertainty range. Status is uncertain if only the upper end exceeds budget. Latency and queue p95 use nearest rank among completed decisions, including late decisions. Timeouts are counted separately. Observed removals appear once, grouped by label.
- `paired.csv` gives the state of both strategies on every item. Among confirmed positives, `review_only` means a gain and `fast_only` means a loss. Review negative and unresolved disagreements separately.
- `silent_audit.csv` gives a reproducible uniform sample without replacement from items with neither timely alert, including late outputs and timeouts. It contains only IDs for blinded manual review. Check these against independent evidence. Keep any adjudication separate from the frozen report. The sample alone cannot establish overall recall or a removal rate.

Keep the inputs, lock and item-level reports private. The example assumptions and validation checks do not establish operating limits for any line.
