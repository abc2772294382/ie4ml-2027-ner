import os
from pathlib import Path
import unittest

import numpy as np
from token_ner.tags import collate,encode,restore,segments,C
from .packing import Words,pack,audit


class Mapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = Words(Path(os.environ.get("QWEN_BASE","base")))

    def test_offsets(self):
        words = ["π","near","(", "🧬","·","Ω","e\u0301","", " PP",")","<|endoftext|>"]
        r, = pack([dict(sentences=[words])],self.t)[0]
        mid = len(r.pieces)//2
        self.assertEqual(r.pieces[:mid],r.pieces[mid+1:])
        self.assertTrue((r.first>mid).all())
        for i,w in enumerate(words):
            ids = r.pieces[r.first[i]:r.last[i]+1]
            self.assertEqual(ids,self.t.word(w,i==0))
        self.assertNotEqual(self.t.word("near",True),self.t.word("near",False))
        self.assertGreater(len(self.t.word("🧬",False)),1)
        self.assertEqual(r.pieces[-1],self.t.pad)

    def test_split_and_negative(self):
        d = dict(sentences=[["a"]*12,[],["x"],["word","!"]],
                 ner=[[[1,10,"Method"],[2,5,"Method"],[1,10,"Task"]],[],[],[]])
        rows,stats = pack([d],self.t,5)
        self.assertEqual(stats["long_sentences"],1)
        y,res = audit([d],rows)
        self.assertEqual(res,dict(roundtrip=3,negative=3,supervised=15))
        ids,mask,f,l,target = collate(rows,self.t.pad,y)
        self.assertTrue((ids[mask==0]==self.t.pad).all())
        for i,r in enumerate(rows):
            n = len(r.first)
            self.assertTrue((target[i,n:]==-100).all())
            self.assertTrue((target[i,:n]>=0).all())
            self.assertTrue((f.reshape(len(rows),-1)[i,:n]-i*ids.shape[1]==r.first).all())
        z = np.eye(5,dtype=np.float32)[np.maximum(target,0)]
        scores = restore(rows,[d],list(zip(rows,z))[::-1])
        self.assertEqual(sorted(segments([d],scores)[0][0]),sorted(map(tuple,d["ner"][0])))
        with self.assertRaises(ValueError):
            restore(rows,[d],list(zip(rows,z))[:-1])
        with self.assertRaises(AssertionError):
            restore(rows,[d],[(rows[0],z[0])]*2)

    def test_order(self):
        docs = [dict(sentences=[["a"],[],["b","c"]]),dict(sentences=[["d"]])]
        rows,_ = pack(docs,self.t)
        self.assertEqual([(r.doc,r.offset,r.sentence.tolist()) for r in rows],[(0,0,[0,2,2]),(1,0,[0])])
        with self.assertRaises(ValueError):
            pack([dict(sentences=[["abcd123456789"]])],self.t,2)

    def test_sentence_constraints(self):
        bad = dict(sentences=[["a"],["b"]],ner=[[[0,1,"Method"]],[]])
        with self.assertRaises(ValueError):
            encode(bad)
        z = np.zeros((2,C,5),np.float32)
        z[0,0,1]=z[1,0,3]=12
        self.assertEqual(segments([bad],[z]),[[{},{}]])


if __name__=="__main__":
    unittest.main()
