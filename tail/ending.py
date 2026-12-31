"""Right-to-left pointer actions over unchanged, left-to-right encoder inputs."""
import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

POINTER = Path(__file__).resolve().parents[1] / "pointer"
sys.path.insert(0, str(POINTER))
from loader import PAD, TAGS, Side, info, sha
from prepare import Words, pack_side

assert __debug__


def reverse_map(cap):
    """Reflect each sentence fragment in its own pack. cap is inclusive."""
    pos = np.arange(len(cap), dtype=np.int64)
    start = np.maximum.accumulate(np.where(np.r_[True, cap[1:] != cap[:-1]], pos, 0))
    rev = start + cap - pos
    assert np.all((start <= rev) & (rev <= cap))
    assert np.array_equal(rev[rev], pos) and np.array_equal(cap[rev], cap)
    return rev


def by_end(gold, owner):
    # A missing span invalidates the terminal decision for every span at that end.
    missed = {b for a, t, b in gold if owner[a] != owner[b]}
    kept = sorted(row for row in gold if row[2] not in missed)
    return np.asarray(kept, "<i4").reshape(-1, 3), np.asarray(sorted(missed), "<i4")


def training(rows, tokenizer):
    # Reuse packing and batch order. Rebuild supervision from the full label set
    # because a span discarded for a shared first word might have a valid last word.
    blob, meta = pack_side("train", rows, tokenizer)
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        arrays = {k: data[k] for k in ("tokens", "words", "ptr", "order")}
    owner = np.repeat(np.arange(len(arrays["ptr"]) - 1), np.diff(arrays["ptr"][:, 1]))
    gold, offset = set(), 0
    for doc in rows:
        for entries in doc["ner"]:
            for a, b, label in entries:
                gold.add((offset + a, TAGS.index(label), offset + b))
        offset += sum(map(len, doc["sentences"]))
    assert len(gold) == meta["unique"] and offset == len(owner)
    target, ignore = by_end(gold, owner)
    arrays.update(target=target, ignore=ignore)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    blob = stream.getvalue()
    del meta["same_start"]
    meta.update(kept=len(target), omitted=len(gold) - len(target), ignored_ends=len(ignore),
                same_end=dict(Counter(Counter(b for a, t, b in gold).values())),
                sha256=sha(blob), bytes=len(blob))
    for key in ("target", "ignore"):
        x = arrays[key]
        meta["arrays"][key] = dict(shape=list(x.shape), dtype=x.dtype.str, sha256=sha(x.tobytes()))
    return blob, meta


def prepare(base, train, blind, out):
    rows = [{k: d[k] for k in ("doc_id", "sentences", "ner")}
            for d in map(json.loads, train.read_bytes().splitlines())]
    held = list(map(json.loads, blind.read_bytes().splitlines()))
    assert rows and held and len({d["doc_id"] for d in rows + held}) == len(rows) + len(held)
    assert all(set(d) == {"doc_id", "sentences"} for d in held)
    tok = Words(base)
    assert tok.pad == PAD and tok.sep == (271,)
    fit, tr = training(rows, tok)
    test, va = pack_side("held", held, tok)
    meta = dict(labels=TAGS, pad=PAD, direction="end", train=tr, held=va,
                train_file=sha(train.read_bytes()), blind_file=sha(blind.read_bytes()))
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("train.npz", fit), ("held.npz", test)):
        with (out / name).open("xb") as f:
            f.write(data)
    with (out / "input.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, allow_nan=False)


class TailSide(Side):
    def __init__(self, root, train):
        assert info(root)["direction"] == "end"
        super().__init__(root, train)
        if not train:
            self.rev = reverse_map(self.cap)
        assert np.array_equal(self.words[self.rev, :2], self.words[:, :2])

    def build_actions(self, record):
        self.rev = rev = reverse_map(self.cap)
        a, t, b = self.target.T
        assert np.all((0 <= a) & (a <= b) & (b < len(rev)) & (t >= 0) & (t < len(TAGS)))
        assert np.all(b <= self.cap[a]) and not np.isin(b, self.ignore).any()
        assert len(self.ignore) == record["ignored_ends"] <= record["omitted"]
        assert len(self.target) + record["omitted"] == record["unique"]
        assert np.all((self.ignore >= 0) & (self.ignore < len(rev)))
        mirrored = np.column_stack((rev[b], t, rev[a]))
        self.target = mirrored[np.lexsort(mirrored.T[::-1])]
        self.ignore = np.sort(rev[self.ignore])
        # The inherited builder needs the count of ignored anchors.
        super().build_actions(dict(record, omitted=record["ignored_ends"]))

    def batch(self, i):
        result = super().batch(i)
        rev = reverse_map(result["cap"])
        for name in ("first", "last", "ix"):
            result[name] = result[name][rev]
        return result

    def test(self):
        seen = np.zeros(len(self.words), np.int64)
        actions = peak = 0
        for i in range(len(self.order)):
            batch = self.batch(i)
            ix = batch["ix"]
            assert len(ix) == len(np.unique(ix))
            seen[ix] += 1
            assert np.array_equal(self.rev[ix[batch["cap"]]], self.cap[ix])
            assert np.all(batch["first"] <= batch["last"]) and batch["last"].max() < batch["ids"].size
            if self.train:
                rows = batch["actions"].copy()
                cols = [0, 2, 4]
                rows[:, cols] = self.rev[ix[rows[:, cols]]]
                loc = np.arange(len(rows))
                head = np.maximum.accumulate(np.where(np.r_[True, np.diff(rows[:, 0]) != 0], loc, 0))
                assert np.array_equal(rows, self.act[self.ap[rows[:, 0]] + loc - head])
                actions += len(rows)
            peak = max(peak, batch["ids"].size)
        assert np.all(seen == (3 if self.train else 1))
        assert actions == (3 * len(self.act) if self.train else 0)
        return dict(rows=len(seen), batches=len(self.order), tokens=len(self.tokens),
                    word_visits=int(seen.sum()), peak_padded=peak, decisions=actions)


def project(words, ix, entities):
    a, t, b = entities.T
    assert np.all((0 <= a) & (a <= b) & (b < len(ix)) & (0 <= t) & (t < len(TAGS)))
    left, right = words[ix[b]], words[ix[a]]
    assert np.array_equal(left[:, :2], right[:, :2])
    assert np.array_equal(right[:, 2] - left[:, 2], b - a)
    return np.column_stack((left[:, :3], right[:, 2], t)).astype("<i4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "train", "blind", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    prepare(**vars(args))
    for fit in (True, False):
        print(TailSide(args.out.resolve(), fit).test())
