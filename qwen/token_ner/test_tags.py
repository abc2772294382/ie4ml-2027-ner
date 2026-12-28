import itertools
import unittest
import numpy as np


from .tags import encode, untag, segments, viterbi, owned, restore, collate, C, O, U, B


class TestTags(unittest.TestCase):
    def test_all_forms(self):
        g = [(0,4,"Method"),(0,0,"Method"),(1,3,"Method"),(0,4,"MLModelGeneric"),
             (5,5,"Method"),(6,6,"Method"),(2,6,"Task")]
        doc = dict(sentences=[["a"]*7,["b"],["c"]],ner=[g,[],[(8,8,"URL")]])
        y = encode(doc)
        out = segments([doc],[np.eye(5,dtype=np.float32)[y]*9])[0]
        self.assertEqual(sorted(out[0]),sorted(g))
        self.assertFalse(out[1])
        self.assertEqual(list(out[2]),[(8,8,"URL")])

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            encode(dict(sentences=[["a"]*5],ner=[[(0,4,"URL"),(1,3,"URL"),(2,2,"URL")]]))
        with self.assertRaises(ValueError):
            list(untag(np.array([[B],[O]])))
        with self.assertRaises(ValueError):
            encode(dict(sentences=[["a"],["b"]],ner=[[(0,1,"Method")],[]]))

    def test_dynamic_program_is_optimal(self):
        rng = np.random.RandomState(45)
        z = rng.normal(size=(3,4,2,5)).astype(np.float32)
        y = viterbi(z,[1,2,4],.5)
        for row,n in enumerate([1,2,4]):
            for k in (0,1):
                def score(tags):
                    return sum(z[row,i,k,t]-.5*(t!=O) for i,t in enumerate(tags))
                best = -np.inf
                for seq in itertools.product(range(5), repeat=n):
                    try:
                        list(untag(np.asarray(seq)[:,None]))
                    except ValueError:
                        continue
                    best=max(score(seq),best)
                self.assertAlmostEqual(score(y[row,:n,k]),best,places=5)

