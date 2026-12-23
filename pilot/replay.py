"""Offline two-shift replay of item-level alert policies. Standard library only."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from random import Random


POLICIES = ("fast", "review")
LABELS = ("positive", "negative", "unknown")
FIELDS = ("shift_id", "item_id", "label", "arrival_ms", "deadline_ms") + tuple(
    f"{p}_{v}" for p in POLICIES for v in ("score", "ready_ms", "queue_ms")
)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def amount(text):
    try:
        x = Decimal(text)
    except InvalidOperation:
        raise ValueError(f"Invalid decimal {text!r}") from None
    if not x.is_finite() or x < 0 or (x and abs(x.adjusted()) > 30):
        raise ValueError("Expected a finite nonnegative amount in ordinary units")
    return Fraction(x)


def trace(row, policy, arrival, deadline):
    score, ready, queued = (row[f"{policy}_{k}"] for k in ("score", "ready_ms", "queue_ms"))
    if not (score or ready or queued):
        return None  # An explicitly missing decision, counted as missed.
    score, ready, queued = float(score), int(ready), int(queued)
    if not (0 <= score <= 1 and 0 <= queued <= ready - arrival):
        raise ValueError(f"Inconsistent {policy} score, timestamp or queue duration")
    return score, ready <= deadline, ready - arrival, queued


def read_shift(path):
    items = {}
    shift = None
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or set(FIELDS) - set(header):
            raise ValueError(f"{path} needs distinct headers including {', '.join(FIELDS)}")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("Wrong number of fields")
                row = {k: v.strip() for k, v in row.items()}
                sid, item = row["shift_id"], row["item_id"]
                if not sid or shift not in (None, sid) or not item or item in items:
                    raise ValueError("Expected one shift and distinct, nonempty item IDs")
                if any(not x[0].isalnum() or not x.isprintable() for x in (sid, item)):
                    raise ValueError("IDs must be printable and start with a letter or digit")
                shift = sid
                label = row["label"].lower() or "unknown"
                removal = row.get("removed", "").lower() or "unknown"
                if label not in LABELS or removal not in ("yes", "no", "unknown"):
                    raise ValueError("Invalid label or removed value")
                start, end = int(row["arrival_ms"]), int(row["deadline_ms"])
                if not 0 <= start < end:
                    raise ValueError("Deadline must follow arrival")
                items[item] = dict(label=label, removed=removal, **{
                    p: trace(row, p, start, end) for p in POLICIES
                })
            except ValueError as error:
                raise ValueError(f"{path}, row {reader.line_num}: {error}") from error
    if not items:
        raise ValueError("Empty shift")
    return shift, items


def calibrate(items, policy, limit):
    # Equal scores enter together. Unknown alerts consume budget conservatively.
    groups = {}
    for row in items.values():
        t = row[policy]
        if t and t[1]:
            groups.setdefault(t[0], Counter())[row["label"]] += 1
    cut, used = None, 0
    for score, counts in sorted(groups.items(), reverse=True):
        used += counts["negative"] + counts["unknown"]
        if used > limit:
            break
        if counts["positive"]:
            cut = score
    return cut  # None disables alerts when no feasible positive exists.


def state(t, cut):
    if t is None:
        return "timeout"
    if not t[1]:
        return "late"
    return "alert" if cut is not None and t[0] >= cut else "silent"


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None


def metrics(items, policy, cut, tonnes, limit):
    states = Counter()
    alerts = Counter()
    latency, queue = [], []
    late_high = missed_positive = 0
    for row in items.values():
        t = row[policy]
        s = state(t, cut)
        states[s] += 1
        if s == "alert":
            alerts[row["label"]] += 1
        if s in ("late", "timeout"):
            missed_positive += row["label"] == "positive"
            late_high += s == "late" and cut is not None and t[0] >= cut
        if t:
            latency.append(t[2])
            queue.append(t[3])
    known = alerts["negative"]
    worst = known + alerts["unknown"]
    positives = sum(r["label"] == "positive" for r in items.values())
    return dict(cutoff=cut, timely_alerts=states["alert"],
                alerts_by_label={k: alerts[k] for k in LABELS},
                positive_without_timely_alert=positives - alerts["positive"],
                recall=alerts["positive"] / positives if positives else None,
                false_per_tonne_min=float(known / tonnes),
                false_per_tonne_max=float(worst / tonnes),
                budget_status="exceeded" if known > limit else
                              "uncertain" if worst > limit else "within",
                late=states["late"], timeouts=states["timeout"],
                missed_deadlines=states["late"] + states["timeout"],
                positive_missed_deadlines=missed_positive, late_above_cutoff=late_high,
                latency_p95_ms=p95(latency), queue_p95_ms=p95(queue))


def summarize(shift, items, path, tonnes, budget, cuts=None):
    mass = amount(tonnes)
    if not mass:
        raise ValueError("Shift tonnes must be positive")
    limit = math.floor(mass * amount(budget))
    if cuts is None:
        cuts = {p: calibrate(items, p, limit) for p in POLICIES}
    labels = Counter(r["label"] for r in items.values())
    observed = Counter((r["label"], r["removed"]) for r in items.values())
    return dict(shift_id=shift, source_sha256=digest(path), tonnes=tonnes,
                budget_per_tonne=budget, allowed_false_alerts=limit, items=len(items),
                labels={k: labels[k] for k in LABELS},
                observed_removals={k: {v: observed[k, v] for v in ("yes", "no", "unknown")}
                                   for k in LABELS},
                policies={p: metrics(items, p, cuts[p], mass, limit) for p in POLICIES})


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def freeze(args):
    if args.sample < 0:
        raise ValueError("Audit sample must be nonnegative")
    shift, items = read_shift(args.csv)
    info = summarize(shift, items, args.csv, args.tonnes, args.budget)
    save(args.out, dict(tool_sha256=digest(Path(__file__)), calibration=info,
                        calibration_ids=sorted(items), sample=args.sample, seed=args.seed))
    return info


def score(args):
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if lock["tool_sha256"] != digest(Path(__file__)):
        raise ValueError("Replay script differs from the calibration version")
    cal = lock["calibration"]
    shift, items = read_shift(args.csv)
    if shift == cal["shift_id"] or items.keys() & set(lock["calibration_ids"]):
        raise ValueError("Shift and item IDs must be disjoint from calibration")
    cuts = {p: cal["policies"][p]["cutoff"] for p in POLICIES}
    info = summarize(shift, items, args.csv, args.tonnes, cal["budget_per_tonne"], cuts)
    info["lock_sha256"] = digest(args.lock)
    pairs = {k: dict(both=0, neither=0, review_only=0, fast_only=0) for k in LABELS}
    silent = []
    args.out.mkdir()
    with (args.out / "paired.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["shift_id", "item_id", "label", "fast", "review", "timely_alert"])
        for item, row in items.items():
            f, r = (state(row[p], cuts[p]) for p in POLICIES)
            key = { (True, True): "both", (False, False): "neither",
                    (False, True): "review_only", (True, False): "fast_only" }[f == "alert", r == "alert"]
            pairs[row["label"]][key] += 1
            if key == "neither":
                silent.append(item)
            writer.writerow([shift, item, row["label"], f, r, key])
    sample = Random(lock["seed"]).sample(sorted(silent), min(len(silent), lock["sample"]))
    with (args.out / "silent_audit.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["shift_id", "item_id"])
        writer.writerows((shift, item) for item in sample)
    info["paired_timely_alerts"] = pairs
    info["silent_audit"] = dict(eligible=len(silent), sampled=len(sample), seed=lock["seed"])
    save(args.out / "summary.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser("freeze", help="Calibrate on shift A and write a new JSON lock")
    a.add_argument("--budget", required=True, help="Maximum false alerts per tonne")
    a.add_argument("--sample", type=int, default=30, help="Silent items to audit in shift B")
    a.add_argument("--seed", type=int, default=20261220)
    b = commands.add_parser("score", help="Replay unseen shift B into a new output directory")
    b.add_argument("lock", type=Path)
    for cmd in (a, b):
        cmd.add_argument("csv", type=Path)
        cmd.add_argument("--tonnes", required=True, help="Measured total tonnes for this shift")
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(freeze(args) if args.command == "freeze" else score(args), indent=2))
    except (ValueError, OSError, csv.Error, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
