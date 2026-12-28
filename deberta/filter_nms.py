"""Deterministic filtering of an existing four-field NER output using its full logits.

Requires Python 3.9+ and NumPy. Input locations are [document index, sentence
index, inclusive first word, inclusive last word] in document-wide coordinates.
No labels from a ground-truth file, training framework, or network are needed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


LABELS = ("DataSource", "Dataset", "DatasetGeneric", "MLModel", "MLModelGeneric",
          "Method", "ModelArchitecture", "ReferenceLink", "Task", "URL")
WIDTH = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(records):
    return b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                    for r in records)


def suppress(entries):
    """Entries have the form (start, end, label, logit), from one sentence."""
    kept = []
    for a, b, label, score in sorted(entries, key=lambda x: (-x[3], x[0], x[1], x[2])):
        for left, right, kind in kept:
            if kind != label:
                continue
            overlap = min(b, right) - max(a, left) + 1
            if 2 * overlap >= max(b, right) - min(a, left) + 1:
                break
        else:
            kept.append((a, b, label))
    return sorted(kept)


def check_locations(documents, loc, scores):
    require(loc.ndim == 2 and loc.shape[1] == 4 and loc.dtype.kind in "iu", "invalid coordinates")
    require(scores.shape == (len(loc), len(LABELS)) and scores.dtype.kind == "f", "invalid logits")
    require(np.isfinite(scores).all(), "nonfinite logits")
    offsets, lengths, first = [], [], []
    total = 0
    for d in documents:
        first.append(len(lengths))
        start = 0
        for sentence in d["sentences"]:
            offsets.append(start)
            lengths.append(len(sentence))
            total += sum(min(i, WIDTH) for i in range(1, len(sentence) + 1))
            start += len(sentence)
    require(total == len(loc) and total > 0, "candidate count mismatch")
    di, si, a, b = loc.astype(np.int64).T
    require(np.all((di >= 0) & (di < len(documents))), "invalid document")
    index = np.array(first)[di] + si
    require(np.all((si >= 0) & (index < np.array(first[1:] + [len(lengths)])[di])), "invalid sentence")
    offset = np.asarray(offsets)[index]
    require(np.all((a >= offset) & (a <= b) & (b < offset + np.asarray(lengths)[index]) &
                   (b - a < WIDTH)), "invalid span")
    keys = (di * (int(a.max()) + 1) + a) * WIDTH + b - a
    require(len(np.unique(keys)) == total, "nonunique span")


def filter_bytes(raw, archive):
    documents = [json.loads(row) for row in raw.splitlines()]
    require(len(set(d["doc_id"] for d in documents)) == len(documents) > 0, "duplicate document")
    for d in documents:
        require(set(d) == {"doc_id", "sentences", "predicted_ner", "predicted_rel"}, "invalid fields")
        require(d["predicted_rel"] == [[] for _ in d["sentences"]], "nonempty relations")
    with np.load(archive, allow_pickle=False) as f:
        require(tuple(f["labels"]) == LABELS, "label order mismatch")
        loc, scores = f["loc"], f["logits"]
    check_locations(documents, loc, scores)
    entries = [[[] for _ in d["sentences"]] for d in documents]
    for r, c in zip(*np.where(scores > 0.0)):
        di, si, a, b = loc[r].tolist()
        entries[di][si].append((a, b, LABELS[c], float(scores[r, c])))
    # Verify the complete unfiltered output before suppressing any predictions.
    restored = []
    for d, groups in zip(documents, entries):
        ner = [sorted(x[:3] for x in group) for group in groups]
        restored.append(dict(doc_id=d["doc_id"], sentences=d["sentences"], predicted_ner=ner,
                             predicted_rel=d["predicted_rel"]))
    restored_raw = canonical(restored)
    require([json.loads(row) for row in restored_raw.splitlines()] == documents,
            "positive logits do not reproduce the unfiltered predictions")
    for record, groups in zip(restored, entries):
        record["predicted_ner"] = [suppress(group) for group in groups]
    filtered = canonical(restored)
    before = sum(len(g) for groups in entries for g in groups)
    after = sum(len(g) for doc in restored for g in doc["predicted_ner"])
    return filtered, dict(documents=len(documents), sentences=sum(map(len, entries)),
                          candidates=len(loc), before=before, after=after, removed=before-after,
                          restored_sha256=digest(restored_raw), output_sha256=digest(filtered))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-sha256")
    parser.add_argument("--logits-sha256")
    args = parser.parse_args()
    raw = args.raw.read_bytes()
    logits_hash = digest(args.logits.read_bytes())
    require(args.raw_sha256 in (None, digest(raw)), "raw hash mismatch")
    require(args.logits_sha256 in (None, logits_hash), "logit hash mismatch")
    output, result = filter_bytes(raw, args.logits)
    with args.out.open("xb") as dst:
        dst.write(output)
    print(json.dumps(dict(result, raw_sha256=digest(raw), logits_sha256=logits_hash), sort_keys=True))


if __name__ == "__main__":
    main()
