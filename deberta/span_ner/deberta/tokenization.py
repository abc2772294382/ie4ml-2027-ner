"""SentencePiece with a separate, explicit word-to-piece map for pre-tokenized inputs."""
from collections import Counter
import json

from transformers import DebertaV2Tokenizer


class Words:
    def __init__(self, base):
        self.hf = DebertaV2Tokenizer.from_pretrained(base, local_files_only=True, do_lower_case=False)
        self.spm = self.hf._tokenizer.spm
        for attr in ("pad_token_id", "cls_token_id", "sep_token_id", "unk_token_id"):
            setattr(self, attr, getattr(self.hf, attr))
        assert [self.pad_token_id, self.cls_token_id, self.sep_token_id, self.unk_token_id] == [0,1,2,3]
        self.cache = {}

    def word(self, w):
        if w not in self.cache:
            self.cache[w] = self.hf.encode(w, add_special_tokens=False, truncation=False)
        return self.cache[w]

    def __call__(self, words, **kwargs):
        return {"input_ids": [self.word(w) for w in words]}

    def audit(self, docs, split):
        checks = []
        for text in ("BERT", "BERT.", "(", ",", "β", "ML-100K", "[CLS]", "[SEP]",
                     "[MASK]", "[UNK]", "[PAD]", " ", "a/b", "\u200b"):
            ids = self.word(text)
            native = self.spm.encode(text, out_type=int)
            checks.append([text, ids, self.word(" "+text), native])
            assert self.word(" "+text) == ids
            if text in self.hf.all_special_tokens:
                assert ids == [self.hf.convert_tokens_to_ids(text)]
            else:
                assert ids == native
        test = ["BERT", "(", "ML-100K", ")", ",", "β", "a/b", "."]
        stream = sum([self.word(w) for w in test], [])
        assert stream == self.spm.encode(" ".join(test), out_type=int)
        assert stream == self.hf.encode(" ".join(test), add_special_tokens=False)
        assert self.hf.build_inputs_with_special_tokens(stream) == [1]+stream+[2]
        stats = Counter()
        words = Counter(w for d in docs for s in d["sentences"] for w in s)
        for w, n in words.items():
            a = self.word(w)
            b = self.spm.encode(w, out_type=int)
            stats["first_space_diff"] += n*(self.word(" "+w) != a)
            stats["native_diff"] += n*(a != b)
            stats["empty"] += n*(not a)
            stats["has_unk"] += n*(3 in a)
            stats["multi"] += n*(len(a)>1)
            stats["words"] += n
            stats["max_pieces"] = max(len(a), stats["max_pieces"])
            if a != b:
                assert any(t in w for t in self.hf.all_special_tokens), "non-special native discrepancy"
            assert all(0 <= k < 128100 for k in a)
        for d in docs:
            for sent in d["sentences"]:
                ids = [p for w in sent for p in self.word(w)]
                ref = self.hf.encode(" ".join(sent), add_special_tokens=False, truncation=False)
                stats["sentence_diff"] += ids != ref
                stats["sentences"] += 1
        assert stats["first_space_diff"] == 0
        print(json.dumps(dict(event="token_check", split=split, stats=stats,
                              probes=checks if split=="train" else [])), flush=True)
