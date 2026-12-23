"""Single-image battery detection fusion. Requires only NumPy."""

import numpy as np


def _iou(a, b):
    """Pairwise continuous xyxy overlap, also valid for an empty b."""
    x, y, r, t = a[:, :4].T[:, :, None]
    X, Y, R, T = b[:, :4].T
    w = np.maximum(0, np.minimum(r, R) - np.maximum(x, X))
    h = np.maximum(0, np.minimum(t, T) - np.maximum(y, Y))
    inter = w * h
    return inter / ((r - x) * (t - y) + (R - X) * (T - Y) - inter)


def _rank(votes, n_models):
    # Missing arms count as zero, including arms empty on this image. A small
    # RMS component softens the penalty for a strong but isolated detection.
    return (0.85 * votes.sum(axis=-1) / n_models
            + 0.15 * np.sqrt((votes * votes).sum(axis=-1) / n_models))


def fuse(predictions):
    """Return up to 60 [x1, y1, x2, y2, score] rows, highest score first.

    Supply one post-NMS array per model/view, in the same coordinate system.
    Scores are for ranking. Choose an operating cutoff on validation data.
    """
    arms = [np.asarray(p, dtype=np.float64).reshape(-1, 5) for p in predictions]
    arms = [a[(a[:, 4] > 0) & (a[:, 2] > a[:, 0]) & (a[:, 3] > a[:, 1])]
            for a in arms]
    # Fix the order of exact ties regardless of how callers enumerate views.
    nonempty = [a[np.lexsort((*a[:, :4].T, -a[:, 4]))] for a in arms if len(a)]
    nonempty.sort(key=lambda a: (-a[0, 4], a.tobytes()))
    if not nonempty:
        return []
    boxes = np.concatenate(nonempty)
    edges = np.cumsum([0, *map(len, nonempty)])
    blocks = list(zip(edges[:-1], edges[1:]))

    # Every raw box is a possible anchor. Let offset boxes contribute partial
    # evidence below the evaluation IoU. A common anchor prevents chaining.
    t = np.clip((_iou(boxes, boxes) - 0.28) / 0.44, 0, 1)
    affinity = t * (2 - t) * boxes[:, 4]
    for lo, hi in blocks:
        affinity[lo:hi, lo:hi] = 0
    np.fill_diagonal(affinity, boxes[:, 4])
    best = np.column_stack([lo + affinity[:, lo:hi].argmax(axis=1)
                            for lo, hi in blocks])
    votes = np.take_along_axis(affinity, best, axis=1)
    rank = _rank(votes, len(arms))

    used = np.zeros(len(boxes), dtype=bool)
    out = np.empty((min(60, len(boxes)), 5))
    count = 0
    while count < len(out):
        k = rank.argmax()
        if rank[k] <= 0:
            break
        present = votes[k] > 0
        ids = best[k, present]
        if used[ids].any():
            # Votes can only decrease. Recompute a stale upper bound only
            # when it reaches first place, allowing a second-best match.
            row = affinity[k]
            row[used] = 0
            best[k] = [lo + row[lo:hi].argmax() for lo, hi in blocks]
            votes[k] = row[best[k]]
            rank[k] = _rank(votes[k], len(arms))
            continue
        # A pair has symmetric localization evidence. Use raw confidence
        # there so an arbitrary tie between anchors cannot move its midpoint.
        # With more arms, damp outliers using agreement with the anchor.
        w = boxes[ids, 4] if len(ids) == 2 else votes[k, present]
        out[count, :4] = (w @ boxes[ids, :4]) / w.sum()
        out[count, 4] = rank[k]
        if count:
            overlap = _iou(out[count:count+1], out[:count])[0]
            if overlap.max() > 0.50:
                # Drop the member most like the previous result. The others
                # may still support a separate, neighboring battery.
                prev = out[overlap.argmax(), None]
                dup = ids[_iou(boxes[ids], prev).argmax()]
                used[dup] = True
                rank[dup] = 0
                continue
        used[ids] = True
        rank[ids] = 0
        count += 1
    return out[:count].tolist()
