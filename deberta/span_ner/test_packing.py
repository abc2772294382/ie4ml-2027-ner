import unittest
import numpy as np

from .packing import pack, batches, collate, LABELS


class Tokenizer:
    cls_token_id, sep_token_id, unk_token_id = 101, 102, 100

    def __call__(self, words, **kwargs):
        return {"input_ids": [[ord(c) for c in word.strip()] for word in words]}


def doc(sentences, labels):
    return {"sentences": sentences, "ner": labels}


class Tests(unittest.TestCase):
    def test_alignment_overlap_and_negative(self):
        docs = [doc([["a", "bb"], [" ", "xyz", "a"]], [[], [
            [2, 3, "MLModelGeneric"], [2, 3, "ModelArchitecture"],
            [2, 3, "ModelArchitecture"], [2, 4, "Method"], [3, 4, "Dataset"]]])]
        (x,), stats = pack(docs, Tokenizer(), True)
        self.assertEqual((stats["negative_sentences"], stats["erased_words"]), (1, 1))
        self.assertEqual((stats["raw"], stats["roundtrip"]), (5, 4))
        self.assertEqual(x.pieces[x.first[2]], 100)
        self.assertEqual(x.pieces[x.last[3]], ord("z"))
        self.assertEqual(x.decode(2, 3, LABELS.index("MLModelGeneric")), (0, 1, 2, 3, "MLModelGeneric"))
        with self.assertRaises(ValueError):
            x.decode(1, 2, 0)
        *_, valid, gold = collate([x])
        self.assertEqual(valid.sum(), 9)
        self.assertEqual(gold.sum(), 4)
        self.assertTrue(valid[0, 0, 0, 1])
        self.assertFalse(gold[0, :, 0, 1].any())

    def test_long_seams_unique_complete(self):
        x = doc([["aa"]*721], [[[190, 253, "Task"], [192, 255, "Method"],
                                 [657, 720, "URL"]]])
        rows, stats = pack([x], Tokenizer(), True)
        coords = [(i+r.offset, j+r.offset) for r in rows for i, j in zip(*np.where(r.valid))]
        expected = [(i, j) for i in range(721) for j in range(i, min(i+64, 721))]
        self.assertEqual(coords, expected)
        self.assertGreater(stats["overlap_windows"], 1)
        self.assertEqual(stats["roundtrip"], 3)
        self.assertLessEqual(max(len(r.pieces) for r in rows), 512)

    def test_context_never_target_or_other_paper(self):
        docs = [doc([["a"]*4, [], ["a"]*4, ["a"]*4], [[], [], [], []]),
                doc([["z", "z"]], [[]])]
        rows, stats = pack(docs, Tokenizer(), True, core=4, normal=8)
        self.assertEqual(stats["candidates"], 33)
        self.assertEqual(stats["with_context"], 3)
        self.assertEqual(stats["owned_starts"], 14)
        for x in rows:
            self.assertEqual(set(x.pieces[1:-1]), {ord("az"[x.doc])})
        self.assertEqual(sum(map(len, batches(rows, 2, True))), 4)

    def test_fail_closed(self):
        for x in [doc([["a"], ["b"]], [[[0, 1, "Task"]], []]),
                  doc([["a"]*65], [[[0, 64, "Task"]]]),
                  doc([["a"*511]], [[]])]:
            with self.assertRaises(ValueError):
                pack([x], Tokenizer(), True)


if __name__ == "__main__":
    unittest.main()
