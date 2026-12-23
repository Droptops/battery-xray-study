# Would a second look change the pick?

On 605 public mixed-waste X-rays, a second detector reviewed 136 scans. The system located **90 of 121 labeled batteries**, up from **86**, with one fewer false alert. Both approaches flagged 61 of the 66 battery-positive scans. The second pass caught one the first pass missed and lost one the first pass caught.

The practical question is whether separating several cells changes what a sorter can remove before the item passes the ejector.

[One-page brief (PDF)](brief.pdf) · [How it works](METHODS.md) · [Try a two-shift comparison](pilot/README.md)

## One stack, three rows

![Eight overlapping proposals on the right of the public BDS image resolve into six candidate regions across three rows.](figures/cell-candidates.png)

The row check found a consistent boundary in three adjacent rows of the [published BDS X-ray](https://batterydetection.com/hubfs/Picture2.png). It suppressed five nested proposals. The six remaining regions are **candidates**. Only a physical inventory could confirm what the stack contains. This example is separate from the scored data.

## What changed on the labeled scans

| WIXray test measure | First pass | Selective second pass |
|---|---:|---:|
| Scans sent to the second detector | 0 | 136 |
| Positive scans flagged | 61 / 66 | 61 / 66 |
| Scans with every battery located | 45 / 66 | 47 / 66 |
| Individual batteries located | 86 / 121 | 90 / 121 |
| Negative scans flagged | 7 / 539 | 6 / 539 |
| Unmatched detection boxes | 21 | 15 |

We scored boxes in descending confidence order. Each box could match one unused label at 50% intersection over union or higher. An alert could still point to the wrong place. Review cleared two false alerts and introduced one. These are observed counts on one split of [WIXray](https://lingtengqiu.github.io/2022/ETHSeg/).

**One reason to keep the original detector.** A separate grouping experiment correctly linked 17 of 19 eligible pairs on a reused test set. It left all 70 single-battery scans unchanged. Three of the 28 links it reported were wrong. One was on a negative scan that already had an alert, so the alert count alone hid the mistake. The grouping experiment failed its acceptance criteria.

## Run the checks

From the repository root with Python 3.11 or newer, run the following command. The replay needs only the standard library and works offline.

```sh
python -B verify.py --full
```

This recounts matches from anonymous records, runs the row rule on eight saved proposals, checks the resulting [pixel coordinates](evidence/candidates.json) and tests the synthetic shift example. The replay starts after inference. It does not require or include the original datasets, trained weights or machine logs.

- [Methods, model code and timing](METHODS.md) cover the experiment, what failed and how to check the optional model components.
- [Two-shift pilot](pilot/README.md) includes synthetic inputs and a tool for comparing decisions against a deadline and a false-alert budget.

## A useful field test

Pick an operating budget on one shift. On a separate shift, compare the two policies on the same items. Count confirmed batteries removed in time, false picks per tonne and batteries left behind. Inspect a sample of items that triggered no alert. For clusters, record whether picking the entire item would have removed all the cells.

This is an independent study using public examples. No BDS line data, sorter measurements or physical removal outcomes were available.
