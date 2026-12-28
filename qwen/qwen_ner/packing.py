"""Word-anchored Qwen causal inputs. Never map a byte or a char offset to a word."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import unicodedata

import numpy as np
from tokenizers import Tokenizer
from token_ner.tags import encode, untag, segments, C, owned

LIMIT = 255

class Words:
    def __init__(self, base):
        path = base/"tokenizer.json"
        spec = json.loads(Path(__file__).with_name("assets.json").read_bytes())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["files"][path.name]["sha256"]
        self.tokenizer = Tokenizer.from_file(str(path))
        self.pad = self.tokenizer.token_to_id("<|endoftext|>")
        self.line = self.encode("\n")
        self.sep = self.encode("\n\n")
        assert self.pad == 151643 and len(self.line)==len(self.sep)==1

    @lru_cache(maxsize=131072)
    def encode(self,text):
        ids = self.tokenizer.encode(text,add_special_tokens=False).ids
        # Qwen's published tokenizer normalizes to NFC within a single original word.
        if ids and self.tokenizer.decode(ids,skip_special_tokens=False) != unicodedata.normalize("NFC",text):
            raise ValueError("noninvertible tokenization")
        if text and not ids:
            raise ValueError("nonempty string lost")
        return tuple(ids)

    def word(self,w,initial):
        if not isinstance(w,str):
            raise TypeError("expected original word string")
        # Preserve the row for a literal empty string, distinguish from right padding by mask.
        if not w:
            return self.encode(" ")
        return self.encode(w if initial else " "+w)


@dataclass
class Row:
    doc: int
    offset: int
    pieces: tuple
    first: np.ndarray
    last: np.ndarray
    sentence: np.ndarray
    complete: bool

    @property
    def valid(self):
        # token_ner tags.owned reads only the diagonal of this zero-stride view.
        n = len(self.first)
        return np.broadcast_to(True,(n,n))


def pack(docs,tok,limit=LIMIT):
    rows, stats = [], Counter()
    digest = hashlib.sha256()
    for di,d in enumerate(docs):
        pieces, starts, ends, sids = [], [], [], []
        pos = 0
        def flush(complete):
            nonlocal pos
            if not pieces:
                return
            core = tuple(pieces)
            shift = len(core)+len(tok.sep)
            row = Row(di,pos,core+tok.sep+core,np.array(starts)+shift,
                      np.array(ends)+shift,np.array(sids),complete)
            assert len(core)<=limit and row.first[0]==shift and row.last[-1]+1==len(row.pieces)
            assert np.all(row.last>=row.first) and np.all(row.first[1:]>row.last[:-1])
            assert owned(row)==len(starts)
            rows.append(row)
            for x in ([di,pos,len(core),len(starts)],row.pieces,row.first,row.last,row.sentence):
                digest.update(np.asarray(x,dtype="<i8").tobytes())
            stats["core_pieces"] += len(core)
            stats["model_pieces"] += len(row.pieces)
            stats["split_packs"] += int(not complete)
            pos += len(starts)
            pieces.clear()
            starts.clear()
            ends.clear()
            sids.clear()

        for si,sent in enumerate(d["sentences"]):
            stats["sentences"] += 1
            if not sent:
                stats["empty_sentences"] += 1
                continue
            words = [tok.word(w,i==0) for i,w in enumerate(sent)]
            size = sum(map(len,words))
            stats["max_sentence"] = max(stats["max_sentence"],size)
            if pieces and len(pieces)+len(tok.line)+size>limit:
                flush(True)
            if pieces:
                pieces.extend(tok.line)
            stats["long_sentences"] += int(size>limit)
            for word,ids in zip(sent,words):
                if not 0<len(ids)<=limit:
                    raise ValueError("cannot fit complete word")
                if len(pieces)+len(ids)>limit:
                    flush(False)
                starts.append(len(pieces))
                pieces.extend(ids)
                ends.append(len(pieces)-1)
                sids.append(si)
                stats["words"] += 1
                stats["max_word"] = max(stats["max_word"],len(ids))
                stats["multi_piece"] += int(len(ids)>1)
                stats["empty_words"] += int(not word)
                stats["unicode"] += int(not word.isascii())
                stats["nfc_changed"] += int(not unicodedata.is_normalized("NFC",word))
            if size>limit:
                flush(False)
        flush(True)
        assert pos==sum(map(len,d["sentences"]))
    stats.update(packs=len(rows),documents=len(docs),max_pieces=max(map(lambda r:len(r.pieces),rows),default=0))
    return rows,dict(stats,pack_sha256=digest.hexdigest())


def batches(rows,shuffle=False,budget=4096):
    bins = {}
    for row in rows:
        length = (len(row.pieces)+63)//64*64
        bins.setdefault(length,[]).append(row)
    out = []
    for k,group in sorted(bins.items()):
        if shuffle:
            random.shuffle(group)
        n = min(16,max(1,budget//k))
        out.extend(group[i:i+n] for i in range(0,len(group),n))
    if shuffle:
        random.shuffle(out)
    return out


def audit(docs,rows):
    targets = [encode(d) for d in docs]
    seen = [np.zeros(len(t),np.int32) for t in targets]
    gold = 0
    negative = 0
    for r in rows:
        seen[r.doc][r.offset:r.offset+owned(r)] += 1
    assert all((s==1).all() for s in seen)
    for d,y in zip(docs,targets):
        # Use production DP as well as the direct inverse.
        decoded = segments([d],[np.eye(5,dtype=np.float32)[y]*10])[0]
        offset = 0
        for s,g,pred in zip(d["sentences"],d["ner"],decoded):
            n = len(s)
            expected = set(map(tuple,g))
            assert {e for e,_ in untag(y[offset:offset+n],offset)} == expected == set(pred)
            offset += n
            gold += len(expected)
            negative += int(not g)
        assert y.shape==(offset,C)
    return targets,dict(roundtrip=gold,negative=negative,supervised=sum(map(len,targets)))
