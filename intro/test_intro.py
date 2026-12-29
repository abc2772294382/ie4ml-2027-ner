from pathlib import Path
from unittest import TestCase
import os
import numpy as np
from .packing import pack,Words,beginning,audit
from token_ner.tags import collate,restore,segments

class TestIntro(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=Words(Path(os.environ.get('QWEN_BASE','base')))

    def test_whole_and_empty(self):
        d=dict(sentences=[[],["a"],[],["b","🧪",""]])
        head=beginning(d,self.t,3)
        self.assertEqual(head,[self.t.word("a",True),self.t.line+self.t.word("b",True)])
        self.assertEqual(beginning(d,self.t,4),head)
        self.assertEqual(pack([dict(sentences=[[]])],self.t)[0],[])
        self.assertEqual(pack([],self.t)[0],[])
        with self.assertRaises(ValueError):
            pack([dict(sentences=[["ab9876543210"]])],self.t,limit=2)

    def test_partition(self):
        a=dict(sentences=[["a"]*15,[],["z"]],ner=[[[1,10,'Task'],[1,10,'Method'],[2,8,'Method']],[],[]])
        b=dict(sentences=[["z"]*13],ner=[[]])
        rr,stats=pack([a,b],self.t,limit=5)
        self.assertEqual([r.prefix_words for r in rr],[0,5,10,15,0,5,10])
        self.assertEqual(rr[1].pieces[:5],rr[0].pieces[:5])
        self.assertEqual(rr[5].pieces[:5],rr[4].pieces[:5])
        self.assertNotEqual(rr[5].pieces[:5],rr[1].pieces[:5])
        target,counts=audit([a,b],rr)
        self.assertEqual(counts,dict(roundtrip=3,negative=3,supervised=29))
        ids,m,f,l,y=collate(rr,self.t.pad,target)
        self.assertTrue((ids[m==0]==self.t.pad).all())
        for j,r in enumerate(rr):
            n=len(r.first)
            self.assertTrue((y[j,n:]==-100).all())
            self.assertTrue((f.reshape(len(rr),-1)[j,:n]-j*ids.shape[1]==r.first).all())
            self.assertTrue((l.reshape(len(rr),-1)[j,:n]-j*ids.shape[1]==r.last).all())
        z=np.eye(5,dtype=np.float32)[np.maximum(y,0)]
        recovered=restore(rr,[a,b],list(zip(rr,z))[::-1])
        self.assertEqual(set(segments([a,b],recovered)[0][0]),set(map(tuple,a["ner"][0])))
        with self.assertRaises(ValueError):
            restore(rr,[a,b],list(zip(rr,z))[:-1])

    def test_words(self):
        d=dict(sentences=[["(", "", "e\u0301", "π", "🧪", ")"]]*18)
        rows,_=pack([d],self.t,limit=15)
        all_ids=[self.t.word(w,i==0) for s in d['sentences'] for i,w in enumerate(s)]
        for r in rows:
            for j,(f,l) in enumerate(zip(r.first,r.last)):
                self.assertEqual(r.pieces[f:l+1],all_ids[r.offset+j])
            self.assertLessEqual(r.prefix_words,r.offset)
            self.assertLessEqual(len(r.pieces)-r.base_length,97)
