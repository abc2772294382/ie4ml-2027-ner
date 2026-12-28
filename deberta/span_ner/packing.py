"""Document-local wordpiece packing. Scores live on original, inclusive word indices."""
import bisect
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

LABELS = ("DataSource", "Dataset", "DatasetGeneric", "MLModel", "MLModelGeneric",
          "Method", "ModelArchitecture", "ReferenceLink", "Task", "URL")
WIDTH = 64


@dataclass
class Pack:
    doc: int
    offset: int
    pieces: list
    first: np.ndarray
    last: np.ndarray
    sentence: np.ndarray
    valid: np.ndarray
    gold: list

    def decode(self, i, j, label):
        if not self.valid[i, j]:
            raise ValueError("masked position")
        return (self.doc, int(self.sentence[i]), i+self.offset, j+self.offset, LABELS[label])


def plans(bounds, ends, width=WIDTH, core=206, normal=254, limit=510):
    """Yield first word, exclusive end of owned starts, last visible word +1, WP budget."""
    start = 0
    while start < len(ends):
        end = int(ends[start])
        if bounds[end] - bounds[start] <= limit:
            while end < len(ends) and bounds[ends[end]] - bounds[start] <= core:
                end = int(ends[end])
            budget = next(n for n in (normal, min(382, limit), limit)
                          if n >= bounds[end]-bounds[start])
            yield start, end, end, budget
            start = end
        else:
            stop = bisect.bisect_right(bounds, bounds[start]+limit, start, end+1)-1
            owned = stop-width+1
            if owned <= start:
                raise ValueError(f"cannot encode {width} intact words from {start} in {limit} pieces")
            yield start, owned, stop, limit
            start = owned


def expand(bounds, start, stop, budget):
    """Use only complete context words. Bounds always describe one document."""
    a, b = start, stop
    while True:
        left = a > 0 and bounds[b]-bounds[a-1] <= budget
        right = b+1 < len(bounds) and bounds[b+1]-bounds[a] <= budget
        if left and (not right or bounds[start]-bounds[a] <= bounds[b]-bounds[stop]):
            a -= 1
        elif right:
            b += 1
        else:
            return a, b


def pack(docs, tokenizer, training=False, width=WIDTH, **kwargs):
    # Tokenize each distinct pre-split word separately. An erased word must still occupy a slot.
    vocab = dict.fromkeys(t for d in docs for s in d["sentences"] for t in s)
    pieces = tokenizer(list(vocab), add_special_tokens=False, truncation=False,
                       return_attention_mask=False, return_token_type_ids=False)["input_ids"]
    if len(pieces) != len(vocab):
        raise ValueError("tokenizer lost a word")
    vocab = dict(zip(vocab, pieces))
    rows, stats = [], Counter(documents=len(docs))
    for di, d in enumerate(docs):
        sentences = d["sentences"]
        tags = d["ner"] if training else [[] for _ in sentences]
        if len(tags) != len(sentences):
            raise ValueError("missing sentence labels")
        bounds, tokens, sent, ends, raw = [0], [], [], [], []
        for si, (words, spans) in enumerate(zip(sentences, tags)):
            start = len(sent)
            end = start+len(words)
            stats["sentences"] += 1
            stats["empty_sentences"] += not words
            stats["negative_sentences"] += int(training and not spans and bool(words))
            for w in words:
                stats["erased_words"] += not vocab[w]
                tokens.extend(vocab[w] or [tokenizer.unk_token_id])
                bounds.append(len(tokens))
                sent.append(si)
                ends.append(end)
            for a, b, label in spans:
                if not start <= a <= b < end:
                    raise ValueError("cross-sentence gold")
                raw.append((di, si, a, b, label))
        stats["words"] += len(sent)
        stats["wordpieces"] += len(tokens)
        stats["raw"] += len(raw)
        expected = set(raw)
        stats["unique"] += len(expected)
        by_start = defaultdict(list)
        for _, si, a, b, label in sorted(expected):
            if b-a+1 > width:
                raise ValueError("training span exceeds declared width")
            by_start[a].append((b, LABELS.index(label)))
        covered, decoded = 0, []
        sent = np.asarray(sent)
        for start, owned, stop, budget in plans(bounds, ends, width=width, **kwargs):
            assert start == covered and start < owned <= stop
            covered = owned
            l, r = expand(bounds, start, stop, budget)
            ids = [tokenizer.cls_token_id] + tokens[bounds[l]:bounds[r]] + [tokenizer.sep_token_id]
            offsets = np.asarray(bounds[start:stop+1])-bounds[l]+1
            assert 1 <= offsets[0] < offsets[-1] < len(ids) <= budget+2
            index = np.arange(start, stop)
            # Each start owns all and only its legal end positions, including across window seams.
            end = np.minimum(index+width, np.asarray(ends[start:stop]))
            assert max(end[:owned-start]) <= stop
            valid = ((index[:, None] <= index) & (index < end[:, None]) & (index[:, None] < owned))
            assert valid.sum() == (end[:owned-start]-index[:owned-start]).sum()
            gold = [(k, a-start, b-start) for a in range(start, owned) for b, k in by_start[a]]
            row = Pack(di, start, ids, offsets[:-1], offsets[1:]-1, sent[start:stop], valid, gold)
            decoded.extend(row.decode(i, j, k) for k, i, j in gold)
            rows.append(row)
            stats["owned_starts"] += owned-start
            stats["with_context"] += int(l < start or r > stop)
            stats["overlap_windows"] += int(stop > owned)
            stats["candidates"] += int(valid.sum())
            stats["packed_pieces"] += len(ids)
        assert covered == len(sent)
        assert set(decoded) == expected and len(decoded) == len(expected)
        assert all(x in expected for x in raw)
        stats["roundtrip"] += len(decoded)
    stats["packs"] = len(rows)
    stats["max_pieces"] = max(len(row.pieces) for row in rows)
    stats["max_words"] = max(len(row.first) for row in rows)
    return rows, dict(stats)


def batches(rows, batch_size, shuffle=False):
    bins = defaultdict(list)
    for x in rows:
        bins[(len(x.pieces)+63)//64, (len(x.first)+63)//64].append(x)
    result = []
    for key, group in sorted(bins.items()):
        if shuffle:
            random.shuffle(group)
        size = min(batch_size, max(1, batch_size*4//key[0]))
        result.extend(group[i:i+size] for i in range(0, len(group), size))
    if shuffle:
        random.shuffle(result)
    return result


def collate(rows, pad=0):
    b = len(rows)
    l = ((max(len(r.pieces) for r in rows)+63)//64)*64
    w = ((max(len(r.first) for r in rows)+63)//64)*64
    ids = np.full((b, l), pad, dtype=np.int64)
    mask = np.zeros_like(ids)
    first = np.zeros((b, w), dtype=np.int64)
    last = np.zeros_like(first)
    valid = np.zeros((b, 1, w, w), dtype=bool)
    gold = np.zeros((b, len(LABELS), w, w), dtype=bool)
    for n, row in enumerate(rows):
        m = len(row.first)
        ids[n, :len(row.pieces)] = row.pieces
        mask[n, :len(row.pieces)] = 1
        first[n, :m] = row.first + n*l
        last[n, :m] = row.last + n*l
        valid[n, 0, :m, :m] = row.valid
        for k, i, j in row.gold:
            gold[n, k, i, j] = True
    return ids, mask, first.flatten(), last.flatten(), valid, gold
