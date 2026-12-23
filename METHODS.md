# How to interpret the results

[Return to the study](README.md) · [Run the synthetic shift comparison](pilot/README.md)

## From baggage scans to mixed waste

The initial [XBI](https://data.mendeley.com/datasets/7f7vgps7cn/1) test covered 1,800 baggage X-rays with 6,911 labeled batteries. Every scan contained a battery, so this split could not measure how often an empty scan would trigger an alert.

| Model | AP50 | AP75 | Median latency per image |
|---|---:|---:|---:|
| DINOv2 ViT-B/14 | 80.98 | 34.00 | 9.99 ms |
| I-JEPA ViT-H/14 | 80.91 | 41.16 | 78.22 ms |
| ResNet-50 C4 | 79.58 | 35.52 | 3.34 ms |
| SSDLite320 MobileNetV3 | 58.18 | 12.69 | 3.12 ms |

Average precision uses a 0–100 scale and requires 50% or 75% intersection over union. The first three rows average three trained heads per encoder. SSDLite had one run. Timings used one warmed GB10, one image at a time, with 448-pixel inputs already on the device. These are historical measurements. The replay below covers the subsequent mixed-waste and grouping experiments.

A model calibrated on [XBAT+ HQ](https://zenodo.org/records/18022530) flagged zero of the 66 positive [WIXray](https://lingtengqiu.github.io/2022/ETHSeg/) scans at its original cutoffs. That failure prompted a separate fit and calibration on mixed waste.

## Selective review

The WIXray experiment used 3,631 fit scans, 800 calibration scans and 605 test scans. We resized each 450-pixel source to 672 pixels for inference. Upsampling adds no new scanner detail. Dense heads trained for 20 epochs on frozen ResNet-50 and DINOv2-B/14 features.

1. Run the ResNet detector. Send a scan to DINOv2 if its highest score falls between the 75th and 98th percentiles of calibration scores, inclusive.
2. On a routed scan, combine the two sets of boxes by overlap and confidence. Otherwise retain the ResNet boxes.
3. Apply a cutoff fixed separately for each policy on the calibration negatives. The budget allowed seven alerts on 704 negatives. The baseline cutoff was 0.512108. The selective cutoff was 0.500101, including on bypassed scans.
4. Visit detections in descending score order. Assign each to its best unused label at intersection over union of at least 0.50. Count any scan with a retained box as alerted, even if the box missed the battery.

The comparison measures the complete policies. Routing, fusion and the cutoff can all affect the result. Reviewing every scan also located 90 batteries and flagged six negative scans, with 13 unmatched boxes. The additional calls did not improve the number of positive scans flagged. A later search over 24 tiled configurations never exceeded 61 positive scans. The configuration selected on calibration increased false alerts to nine.

### When timing matters

Two GB10 systems ran a single pass per mode using the same shuffled inputs. At full load, the asynchronous pipeline could queue up to four requests. Admission starts the full-load clock. The paced run starts the clock at scheduled arrival. These measurements exclude acquisition, initial resize and actuation.

| Lab mode | Scans per second | 95th percentile elapsed | Above 100 ms |
|---|---:|---:|---:|
| First pass only | 161.7 | 6.2 ms | 0 |
| Serial verification | 69.5 | 41.2 ms | 0 |
| Asynchronous at full load | 120.7 | 131.3 ms | 80 |
| Asynchronous paced at 30 scans/s | 30.0 | 43.5 ms | 0 |

The 100 ms window is an illustration. An operating line needs its own decision deadline, measured travel time, queueing and removal outcomes. The [pilot](pilot/README.md) uses synthetic examples to test that calculation.

## Automatic grouping

The regression set reuses the same 605 WIXray scans and adds 84 labeled XBAT+ HQ scans. Do not add the two studies together as independent observations. A pair was eligible when a scan had exactly two labels of similar size, close together, with at most 0.20 mutual overlap. Eligibility was used for scoring only.

The baseline localized both labels in 16 of those 19 cases. Two neighbor detectors proposed additional boxes or links, with multiple views followed by a second check on their combined region. For credit, two final detections had to link to two distinct labels at 0.50 overlap or higher. We used maximum-cardinality matching for this check.

| Dataset | Verified eligible pairs | Wrong links across all scans | Matched labels before / after |
|---|---:|---:|---:|
| WIXray | 1 / 2 | 2 | 90 / 90 |
| XBAT+ HQ | 16 / 17 | 1 | 80 / 81 |

Across 689 scans, alerts stayed at 7 of 566 negatives and there were 19 unmatched boxes in both versions. The goal was all 19 pairs with no new errors. One missed pair fell just below the cutoff. The other lacked a stable second proposal. A lower cutoff alone would not fix both. This set has been used repeatedly and cannot establish performance on a new line.

## What the replay can verify

The [scorer](methods/scoring.py) reads compact records. Identical outcomes share a row with multiplicity `n`. Label and box indices start again within each record. No source filenames, per-image hashes, scan order or benchmark image coordinates are needed.

- [Review records](evidence/review.json) retain the routing flag and the eligible label indices for each box, in overlap order. Boxes are in confidence order. `fast` and `relaxed` apply the two cutoffs to the first pass. `fused` applies the selective cutoff to the combined detections. An empty outer list means no alert. An empty inner list means a box with no qualifying label.
- [Pair records](evidence/pairs.json) contain the scored eligibility flag, the candidate label indices for each final box and the index pairs the model linked. The initial boxes are the first `initial` entries. The experiment only appended one box across all scans and never moved or removed an initial box. The scorer independently checks distinct matches for every link.
- [Row proposals](evidence/proposals.json) are separate from the benchmark. The [row rule](methods/rows.py) checks repeated boundaries and corroboration from both models on the [public BDS example](https://batterydetection.com/hubfs/Picture2.png). It suppresses proposals more than 82% contained within accepted rows. The replay maps the candidate boxes back to the 923 by 854 source frame. It does not infer a battery type or verify physical inventory.

The records support a recount at the recorded operating points. They preserve the ranking of eligible matches without their raw overlap values. Switching to maximum-cardinality assignment gave the same total matches for each policy on these records. The replay cannot independently validate the source labels or ranks, rerun training, retune the detector or repeat the timing study. The [checksums](SHA256SUMS) cover the included evidence, brief and annotated figure.

## Optional model components

The [dense head](methods/dense.py), [box fusion](methods/consensus.py) and [review policy](methods/review.py) are available for inspection. The policy takes post-suppression boxes in a common coordinate system and calls a second detector only when needed. Calibrate thresholds on the intended stream before using these components in a new experiment.

With NumPy and PyTorch installed, run a separate CPU smoke test on generated tensors and boxes. This checks the forward pass, loss, gradients, decoding, fusion and routing.

```sh
python -B -m unittest methods.test_models
```

Original datasets, published images and model weights remain subject to their respective source terms. The annotated public example is included for discussion with the image publisher.
