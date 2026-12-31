"""Small synthetic checks for reflected axes, end labels and exact agreement."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ending import TAGS, TailSide, by_end, project, reverse_map
from merge import digest, merge, supplement


class TailTests(unittest.TestCase):
    def test_fragments(self):
        cap = np.array([2, 2, 2, 3, 5, 5])
        rev = reverse_map(cap)
        np.testing.assert_array_equal(rev, [2, 1, 0, 3, 5, 4])
        words = np.array([[0, 0, i] for i in range(4)] + [[0, 1, 4], [0, 1, 5]])
        decoded = project(words, rev, np.array([[0, 3, 2], [1, 1, 1], [4, 2, 5]]))
        np.testing.assert_array_equal(decoded, [[0, 0, 0, 2, 3], [0, 0, 1, 1, 1], [0, 1, 4, 5, 2]])

    def test_shared_end(self):
        gold = {(0, 0, 2), (2, 1, 2), (0, 1, 1), (0, 2, 1), (2, 2, 3)}
        obj = TailSide.__new__(TailSide)
        obj.words = np.zeros((4, 5), dtype=np.int64)
        obj.cap = np.array([1, 1, 3, 3])
        obj.target, obj.ignore = by_end(gold, np.array([0, 0, 1, 1]))
        obj.build_actions(dict(ignored_ends=1, omitted=2, unique=5, kept=3))
        np.testing.assert_array_equal(obj.ignore, [3])
        np.testing.assert_array_equal(obj.target, [[0, 1, 1], [0, 2, 1], [2, 2, 3]])
        self.assertEqual(len(obj.act), 6)

    def test_agreement(self):
        original = [(0, 0, 1, 4, 0)]
        rows = [(0, 0, 4, 5, 0), (1, 0, 1, 1, 0), (0, 0, 2, 3, 1),
                (0, 1, 1, 2, 0), (0, 0, 5, 5, 0), (0, 0, 5, 6, 0)]
        self.assertEqual(supplement(original, rows, rows[::-1]), sorted(rows[1:]))
        self.assertEqual(supplement([], rows[4:], rows[3:5]), [rows[4]])
        self.assertFalse(supplement(original, rows[:1], rows[1:]))
        self.assertFalse(supplement([], [], []))

    def test_reject(self):
        for bad in ([(0, 0, 0, 1, 0)] * 2, [(0, 0, -1, 0, 0)], [(0, 0, 0, 0, 10)],
                    [(0, 0, 2, 1, 0)], [(0, 0, 1.0, 2, 0)], [(0, 0, 1, True, 0)]):
            with self.assertRaises(ValueError):
                supplement([], bad, [])

    def test_merge(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            blind, base, left, right, out = [root / name for name in ("input", "base", "left", "right", "merged")]
            doc = dict(doc_id="synthetic", sentences=[["one", "two"], ["three"]])
            blind.write_text(json.dumps(doc), encoding="utf-8")
            base.write_text(json.dumps(dict(doc, predicted_rel=[[], []], predicted_ner=[[[0, 0, TAGS[0]]], []])),
                            encoding="utf-8")
            for name, side, loc in (("pointer.json", "start", left), ("tail.json", "end", right)):
                loc.mkdir()
                path = loc / "pred.npy"
                np.save(path, np.array([[0, 0, 0, 1, 0], [0, 1, 2, 2, 3]], dtype="<i4"))
                meta = dict(blind_file=digest(blind), train_file="shared", spans=digest(path))
                if side == "end":
                    meta.update(direction=side)
                (loc / name).write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(merge(blind, base, left, right, out), 1)
            self.assertEqual(json.loads(out.read_bytes())["predicted_ner"], [[[0, 0, TAGS[0]]], [[2, 2, TAGS[3]]]])
            path.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                merge(blind, base, left, right, root / "bad")


if __name__ == "__main__":
    unittest.main()
