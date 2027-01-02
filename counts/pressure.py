"""Document-level, centered count pressure calibration."""
import numpy as np
from scipy.special import expit

def pressure(count, reference):
    if not reference:
        return 0.
    return float(np.clip(20. * (count - reference) / reference, -1., 1.))

def observation(record, x):
    prob = expit(record["offset"])
    if len(prob) == 0:
        return None
    scale = float(np.sum(prob * (1. - prob)))
    if not scale > 0:
        raise ValueError("Invalid curvature")
    residual = np.sum(record["y"] - prob) / scale
    return x, float(np.clip(residual, -2., 2.))

def fit(rows):
    x, y = np.asarray([r for r in rows if r is not None], dtype=float).T
    if len(x) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Insufficient calibration data")
    center = float(x.mean())
    x = x - center
    slope = float((x @ (y - y.mean())) / (10. + x @ x))
    return dict(center=center, slope=slope)

def decide(record, x, threshold, models):
    if not models:
        raise ValueError("Missing fits")
    shift = np.clip([m["slope"] * (x - m["center"]) for m in models], -.5, .5)
    if not np.isfinite(shift).all():
        raise ValueError("Invalid correction")
    selected = set(record["g"])
    actions = []
    for j, (q, direction) in enumerate(record["rows"]):
        sure = float(np.min(direction * (record["offset"][j] - threshold + shift)))
        if sure > 0:
            actions.append((-sure, q, direction))
    taken = set()
    log = []
    for neg, q, sign in sorted(actions):
        if q[0] in taken:
            continue
        if (q in selected) != (sign == -1):
            raise ValueError("Action conflicts with current state")
        taken.add(q[0])
        selected.symmetric_difference_update([q])
        log.append(dict(row=q, sign=sign, margin=-neg))
    if len(record["g"] ^ selected) != len(log):
        raise ValueError("Cardinality")
    return dict(final=sorted(selected), edits=log, shifts=shift.tolist())
