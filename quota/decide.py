"""Apply a training-derived break-even threshold to a stable per-paper order."""
import numpy as np

CUTOFF = 0.4334092545668212
BASE_CUTOFF = 0.38


def limits(k, n):
    if not 0 <= k <= n:
        raise ValueError("Invalid reference count")
    slack = (k + 19) // 20
    return max(0, k - slack), min(n, k + slack)


def validate(coords, baseline, adjusted):
    if coords.ndim != 2 or coords.shape[1] != 5 or coords.dtype.kind not in "iu":
        raise ValueError("Expected integer paper, sentence, start, end, type rows")
    if (coords < 0).any() or (coords[:, 2] > coords[:, 3]).any() or (coords[:, 4] >= 10).any():
        raise ValueError("Invalid coordinate")
    if len(set(map(tuple, coords.tolist()))) != len(coords):
        raise ValueError("Duplicate candidate")
    for score in (baseline, adjusted):
        if score.shape != (len(coords),) or score.dtype.kind != "f" or not np.all((0 <= score) & (score <= 1)):
            raise ValueError("Invalid probabilities")


def select(coords, baseline, adjusted):
    validate(coords, baseline, adjusted)
    keep = np.zeros(len(coords), dtype=bool)
    for doc in np.unique(coords[:, 0]):
        row = np.flatnonzero(coords[:, 0] == doc)
        k = int((baseline[row] >= BASE_CUTOFF).sum())
        lo, hi = limits(k, len(row))
        size = min(hi, max(lo, int((adjusted[row] >= CUTOFF).sum())))
        order = np.argsort(-adjusted[row], kind="stable")
        keep[row[order[:size]]] = True
    return keep
