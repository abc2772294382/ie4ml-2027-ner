"""Keep the calibrated predictions. Add only jointly proposed, uncovered mentions."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pointer"))
from loader import TAGS


def supplement(original, first, last):
    """Rows contain document, sentence, inclusive word bounds, and class."""
    occupied = defaultdict(list)
    groups = []
    for rows in (original, first, last):
        unique = set()
        for row in rows:
            if len(row) != 5 or any(type(x) is not int for x in row):
                raise ValueError("Expected five integers")
            d, j, a, b, t = row
            if min(d, j, a, t) < 0 or b < a or t >= len(TAGS) or tuple(row) in unique:
                raise ValueError("Invalid or duplicate prediction")
            unique.add(tuple(row))
        groups.append(unique)
    for d, j, a, b, t in groups[0]:
        occupied[d, j, t].append((a, b))
    additions = []
    for row in sorted(groups[1] & groups[2]):
        d, j, a, b, t = row
        if not any(x <= b and y >= a for x, y in occupied[d, j, t]):
            additions.append(row)
    return additions


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_spans(root, side, blind_sha, train_sha=None):
    manifest = "pointer.json" if side == "start" else "tail.json"
    meta = json.loads((root / manifest).read_bytes())
    if meta.get("direction", "start") != side or meta["blind_file"] != blind_sha:
        raise ValueError("Incompatible model or blind input")
    if train_sha is not None and meta["train_file"] != train_sha:
        raise ValueError("Different training split")
    path = root / "pred.npy"
    if digest(path) != meta["spans"]:
        raise ValueError("Changed prediction file")
    spans = np.load(path, allow_pickle=False)
    if spans.ndim != 2 or spans.shape[1] != 5 or spans.dtype.str != "<i4":
        raise ValueError("Invalid coordinate format")
    return spans.tolist(), meta["train_file"]


def merge(blind, baseline, first, last, out):
    docs = list(map(json.loads, blind.read_bytes().splitlines()))
    rows = list(map(json.loads, baseline.read_bytes().splitlines()))
    if not docs or len(rows) != len(docs) or len({d["doc_id"] for d in docs}) != len(docs):
        raise ValueError("Document mismatch")
    original, bounds = [], []
    for i, (doc, row) in enumerate(zip(docs, rows)):
        if (set(doc) != {"doc_id", "sentences"} or
                set(row) != set(doc) | {"predicted_ner", "predicted_rel"} or
                any(row[k] != v for k, v in doc.items())):
            raise ValueError("Source mismatch")
        limits = [0]
        for sentence in doc["sentences"]:
            limits.append(limits[-1] + len(sentence))
        bounds.append(limits)
        if len(row["predicted_ner"]) != len(limits) - 1 or row["predicted_rel"] != [[] for _ in doc["sentences"]]:
            raise ValueError("Sentence mismatch or nonempty relations")
        for j, spans in enumerate(row["predicted_ner"]):
            original.extend((i, j, a, b, TAGS.index(label)) for a, b, label in spans)
    source = digest(blind)
    left, train_sha = read_spans(first, "start", source)
    right, _ = read_spans(last, "end", source, train_sha)
    additions = supplement(original, left, right)
    for i, j, a, b, _ in original + left + right:
        if i >= len(bounds) or j + 1 >= len(bounds[i]) or not bounds[i][j] <= a <= b < bounds[i][j + 1]:
            raise ValueError("Span outside sentence")
    for i, j, a, b, t in additions:
        rows[i]["predicted_ner"][j].append([a, b, TAGS[t]])
    with out.open("xb") as f:
        for doc, row in zip(docs, rows):
            result = dict(doc, predicted_ner=[sorted(g) for g in row["predicted_ner"]],
                          predicted_rel=row["predicted_rel"])
            f.write((json.dumps(result, ensure_ascii=False) + "\n").encode())
    return len(additions)


if __name__ == "__main__":
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("blind", "baseline", "first", "last", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    print("Added", merge(**vars(parser.parse_args())))
