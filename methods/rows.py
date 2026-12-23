"""Repeat the row check using saved proposal-level evidence from the public example."""
from math import log, prod
from statistics import mean


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a, b):
    return prod(max(0, min(a[i+2], b[i+2]) - max(a[i], b[i])) for i in (0, 1))


def iou(a, b):
    common = intersection(a, b)
    return common / (area(a) + area(b) - common)


def qualifies(row):
    seam = row["seam"]
    return (seam is not None and seam["persist"] >= 0.90
            and min(row["count"]) >= 3 and min(row["nms"]) >= 6
            and min(row["support"]) >= 0.08
            and mean(row["visual"]) >= 0.35 and max(row["visual"]) >= 0.55)


def consistent(first, second):
    a, b = first["box"], second["box"]
    u = [a[i+2] - a[i] for i in (0, 1)]
    v = [b[i+2] - b[i] for i in (0, 1)]
    axis = u.index(max(u))
    distance = [abs(a[i]+a[i+2]-b[i]-b[i+2]) / (u[i]+v[i]) for i in (0, 1)]
    return (v.index(max(v)) == axis
            and max(abs(log(u[i]/v[i])) for i in (0, 1)) < 0.30
            and 0.67 <= distance[axis] <= 1.43 and distance[1-axis] < 0.28
            and abs(first["seam"]["fraction"] - second["seam"]["fraction"]) <= 0.16
            and iou(a, b) < 0.18)


def group(proposals):
    """Keep supported parents, suppress nested proposals and retain unrelated boxes."""
    eligible = [i for i, row in enumerate(proposals) if qualifies(row)]
    supported = {i for i in eligible if any(
        i != j and consistent(proposals[i], proposals[j]) for j in eligible)}
    parents, hidden, remaining = [], [], []
    for i in sorted(range(len(proposals)), key=lambda j: -area(proposals[j]["box"])):
        box = proposals[i]["box"]
        if any(intersection(box, p["box"]) / area(box) > 0.82 for p in parents):
            hidden.append(box)
        elif i in supported:
            parents.append(proposals[i])
        else:
            remaining.append(box)
    return parents, hidden, remaining


def original_pixels(parents):
    """Undo the 672-square resize and top padding of the 923 by 854 source."""
    boxes = [[round(x*923/672 - (34 if i % 2 else 0), 2) for i, x in enumerate(b)]
             for row in parents for b in row["seam"]["boxes"]]
    return sorted(boxes, key=lambda b: (b[1], b[0]))
