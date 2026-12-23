"""Selective second pass for detector outputs in the same coordinate frame.

Inputs are lists of [x1, y1, x2, y2, confidence] after suppression.
The public study cutoffs are specific to the original calibration split.
"""
from .consensus import fuse

LOW = 0.03568329568952322
HIGH = 0.9979509127140045
FAST_CUT = 0.5121076703071595
REVIEW_CUT = 0.500100818874092


def needs_review(fast):
    best = max((box[4] for box in fast), default=0.0)
    return LOW <= best <= HIGH


def select(fast, second_pass):
    """Call the verifier lazily. Apply the review policy cutoff even on bypass."""
    routed = needs_review(fast)
    boxes = fuse([fast, second_pass()]) if routed else fast
    return routed, [box for box in boxes if box[4] >= REVIEW_CUT]


def baseline(fast):
    return [box for box in fast if box[4] >= FAST_CUT]
