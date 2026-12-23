"""Recount matched labels from local box-to-label edges, without image IDs or coordinates."""
from collections import Counter


def greedy(boxes):
    """Boxes are in confidence order. Candidate labels are in decreasing IoU order."""
    used = set()
    for candidates in boxes:
        for label in candidates:
            if label not in used:
                used.add(label)
                break
    return len(used)


def max_matches(boxes):
    """Maximum cardinality one-to-one assignment by augmenting paths."""
    owner = {}

    def assign(box, seen):
        for label in boxes[box]:
            if label in seen:
                continue
            seen.add(label)
            if label not in owner or assign(owner[label], seen):
                owner[label] = box
                return True
        return False

    return sum(assign(i, set()) for i in range(len(boxes)))


def validate(row, boxes):
    if type(row["n"]) is not int or row["n"] <= 0:
        raise ValueError("Invalid multiplicity")
    for box in boxes:
        if len(box) != len(set(box)) or any(type(i) is not int or
                                             not 0 <= i < row["labels"] for i in box):
            raise ValueError("Invalid label index")


def review(rows):
    totals = Counter()
    for row in rows:
        n, size = row["n"], row["labels"]
        routed = row["route"]
        fast = row["fast"]
        selected = row["fused"] if routed else row["relaxed"]
        totals["scans"] += n
        totals["positive" if size else "negative"] += n
        totals["labels"] += n * size
        totals["routed"] += n * routed
        if bool(fast) != bool(selected):
            change = "gain" if selected else "loss"
            totals[("positive_" if size else "negative_") + change] += n
        for name, boxes in (("fast", fast), ("review", selected), ("all", row["fused"])):
            validate(row, boxes)
            hits = greedy(boxes)
            totals[name + "_alerts"] += n * bool(size and boxes)
            totals[name + "_false"] += n * bool(not size and boxes)
            totals[name + "_located"] += n * bool(hits)
            totals[name + "_hits"] += n * hits
            totals[name + "_complete"] += n * (size > 0 and size == hits)
            totals[name + "_extras"] += n * (len(boxes) - hits)
    return totals


def pairs(rows):
    totals = Counter()
    for row in rows:
        n, size = row["n"], row["labels"]
        boxes, links = row["boxes"], row["links"]
        validate(row, boxes)
        if not 0 <= row["initial"] <= len(boxes) or (row["eligible"] and size != 2):
            raise ValueError("Invalid baseline or eligibility")
        before = boxes[:row["initial"]]
        a, b = max_matches(before), max_matches(boxes)
        totals["scans"] += n
        totals["before"] += n*a
        totals["after"] += n*b
        totals["prior_extras"] += n*(len(before)-a)
        totals["extras"] += n*(len(boxes)-b)
        totals["added_extras"] += n*max(0, len(boxes)-b-len(before)+a)
        if size == 0:
            totals["negatives"] += n
            totals["false_before"] += n*bool(before)
            totals["false_after"] += n*bool(boxes)
            totals["new_alerts"] += n*(bool(boxes) and not before)
            totals["negative_links"] += n*len(links)
        if size == 1:
            totals["singles"] += n
            totals["single_changes"] += n*(before != boxes)
            totals["single_links"] += n*len(links)
        matched = False
        seen = set()
        for pair in links:
            if (len(pair) != 2 or len(set(pair)) != 2 or seen.intersection(pair)
                    or any(not 0 <= i < len(boxes) for i in pair)):
                raise ValueError("Each link needs two distinct, unclaimed detections")
            seen.update(pair)
            correct = max_matches([boxes[i] for i in pair]) == 2
            matched |= correct
            totals["links"] += n
            totals["wrong"] += n*(not correct)
        if row["eligible"]:
            totals["eligible"] += n
            totals["initial_pairs"] += n*(a == 2)
            totals["verified"] += n*matched
    return totals
