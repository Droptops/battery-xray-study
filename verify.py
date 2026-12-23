"""Recount the evidence. No image downloads, model loading or new timing measurements."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

from methods import rows, scoring

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def check_inputs():
    paths = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        p = ROOT / name
        check(p not in paths and (p.parent in (DATA, ROOT / "figures") or p == ROOT / "brief.pdf"),
              "Unexpected input path")
        check(sha256(p.read_bytes()).hexdigest() == expected, f"Changed input {name}")
        paths.add(p)
    files = set(DATA.iterdir()) | set((ROOT / "figures").iterdir()) | {ROOT / "brief.pdf"}
    check(len(paths) == 6 and paths == files, "Input inventory changed")


def check_values(result, **values):
    for k, expected in values.items():
        check(k in result and result[k] == expected, f"{k} expected {expected}, found {result.get(k)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="also run the scoring and synthetic shift tests")
    args = parser.parse_args()
    check_inputs()

    r = scoring.review(read("review"))
    check_values(r, scans=605, labels=121, positive=66, negative=539, routed=136,
                 fast_alerts=61, review_alerts=61, fast_hits=86, review_hits=90,
                 fast_false=7, review_false=6, fast_extras=21, review_extras=15,
                 fast_located=59, review_located=60, fast_complete=45, review_complete=47,
                 positive_gain=1, positive_loss=1, negative_gain=1, negative_loss=2,
                 all_alerts=61, all_hits=90, all_false=6, all_extras=13)
    print(f"WIXray | {r['routed']}/{r['scans']} reviewed | "
          f"{r['fast_hits']} to {r['review_hits']} of {r['labels']} batteries located | "
          f"{r['fast_false']} to {r['review_false']} false alerts")
    print(f"Positive alerts | {r['review_alerts']}/{r['positive']} both ways | "
          f"{r['positive_gain']} gained and {r['positive_loss']} lost")

    data = read("pairs")
    p = scoring.pairs(data)
    check_values(p, scans=689, negatives=566, before=170, after=171, links=28, wrong=3,
                 negative_links=1, added_extras=0, prior_extras=19, extras=19, eligible=19,
                 initial_pairs=16, verified=17, singles=70, single_changes=0, single_links=0,
                 false_before=7, false_after=7, new_alerts=0)
    for dataset, counts in [("WIXray", (605, 2, 1, 2)), ("XBAT+", (84, 17, 16, 1))]:
        sub = scoring.pairs([r for r in data if r["dataset"] == dataset])
        check_values(sub, scans=counts[0], eligible=counts[1], verified=counts[2], wrong=counts[3])
    print(f"Grouping rejected | {p['verified']}/{p['eligible']} pairs | "
          f"{p['wrong']}/{p['links']} incorrect links | {p['negative_links']} on a negative scan")

    parents, hidden, rest = rows.group(read("proposals"))
    boxes = rows.original_pixels(parents)
    check((len(parents), len(hidden), len(rest)) == (3, 5, 0), "Unexpected row count")
    check(len(boxes) == 6 and boxes == read("candidates"), "Candidate coordinates changed")
    check(all(0 <= x < r <= 923 and 0 <= y < b <= 854 for x, y, r, b in boxes), "Outside image")
    check(all(rows.iou(a, b) == 0 for a, b in combinations(boxes, 2)), "Overlapping candidates")
    print(f"Public example | {len(parents)} rows | {len(boxes)} candidates | inventory unknown")
    if args.full:
        for directory, test in ((ROOT, "test_study"), (ROOT / "pilot", "test_replay")):
            subprocess.run([sys.executable, "-B", "-m", "unittest", test], cwd=directory, check=True)
    print("PASS | Archived counts and public example reproduced offline")


if __name__ == "__main__":
    main()
