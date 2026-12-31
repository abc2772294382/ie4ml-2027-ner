"""Estimate the count cutoff using training-only out-of-fold proposals."""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from decide import BASE_CUTOFF, limits, validate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deberta"))
from evaluation import data, matching


def solve(log_odds, increments, target):
    x = np.asarray(log_odds, dtype=np.float64)
    y = np.asarray(increments)
    if not (x.ndim == 1 and x.shape == y.shape and np.isfinite(x).all()):
        raise ValueError("Invalid margins")
    if set(y.tolist()) != {0, 1} or not 0 < target < .5:
        raise ValueError("Need both outcomes and an interior break-even level")
    lo, hi = -float(x.max()) - 48., -float(x.min()) + 48.
    total = int(y.sum())
    for _ in range(100):
        mid = (lo + hi) / 2.
        predicted = np.exp(-np.logaddexp(0., -x - mid)).sum()
        if predicted < total:
            lo = mid
        else:
            hi = mid
    bias = (lo + hi) / 2.
    cutoff = 1. / (1. + math.exp(bias) * (1. - target) / target)
    return bias, cutoff


def margins(paper, c, baseline, adjusted):
    """Recompute all matches in the affected sentence after each addition."""
    offsets = np.cumsum([0] + list(map(len, paper.sentences)))
    truth = [sorted(set(sent)) for sent in paper.entities]
    selected = [set() for _ in truth]
    k = int(np.count_nonzero(baseline >= BASE_CUTOFF))
    lo, hi = limits(k, len(c))
    order = np.argsort(-adjusted, kind="stable")
    gains = []
    hits = np.zeros(len(truth), dtype=np.int64)

    def entry(index):
        _, j, a, b, label = map(int, c[index])
        if not (0 <= j < len(truth) and offsets[j] <= a <= b < offsets[j + 1]):
            raise ValueError("Candidate outside sentence")
        return j, (a, b, data.LABELS[label])

    for index in order[:lo]:
        j, span = entry(index)
        selected[j].add(span)
    for j, sent in enumerate(truth):
        hits[j] = len(matching.pair(sent, sorted(selected[j]))[1])
    at_k = int(hits.sum())
    for count, index in enumerate(order[lo:hi], lo + 1):
        j, span = entry(index)
        selected[j].add(span)
        revised = len(matching.pair(truth[j], sorted(selected[j]))[1])
        gains.append(revised - int(hits[j]))
        hits[j] = revised
        if count == k:
            at_k = int(hits.sum())
    q = adjusted[order[lo:hi]].astype(np.float64)
    if not np.all((q > 0) & (q < 1)):
        raise ValueError("Need interior probabilities near the cutoff")
    return np.log(q) - np.log1p(-q), gains, (sum(map(len, truth)), k, at_k)


def calibrate(papers, coords, baseline, adjusted):
    validate(coords, baseline, adjusted)
    if set(coords[:, 0]) != set(range(len(papers))):
        raise ValueError("Supply one out-of-fold proposal group per training paper")
    x, y = [], []
    totals = np.zeros(3, dtype=np.int64)
    for d, paper in enumerate(papers):
        ix = coords[:, 0] == d
        score, reward, counts = margins(paper, coords[ix], baseline[ix], adjusted[ix])
        x.extend(score)
        y.extend(reward)
        totals += counts
    gold, predicted, hit = map(int, totals)
    if not gold + predicted:
        raise ValueError("Empty training totals")
    target = hit / (gold + predicted)
    bias, cutoff = solve(x, y, target)
    return dict(events=len(y), positives=sum(y), gold=gold, predicted=predicted, hit=hit,
                target=target, bias=bias, cutoff=cutoff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    args = parser.parse_args()
    docs, _ = data.load(args.train, "ner")
    with np.load(args.proposals, allow_pickle=False) as z:
        print(calibrate(list(docs.values()), z["coords"], z["baseline"], z["adjusted"]))
