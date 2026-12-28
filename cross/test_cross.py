"""Small deterministic checks with fictional papers. No weights or accelerator required."""
import contextlib
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
import apply
from rank import labels
from select_oof import nms,choose
import span_scores
import signals as sig

class CrossTests(unittest.TestCase):
    def test_groups_are_disjoint_and_blind(self):
        raw=[dict(doc_id=f'paper-{i:03d}',sentences=[['x']],ner=[[]]) for i in range(80)]
        ids=[d['doc_id'] for d in raw]
        shuffled=sorted(ids)
        random.Random(45).shuffle(shuffled)
        groups=[[k for k in ids if k in shuffled[i::4]] for i in range(4)]
        for i,held in enumerate(groups):
            train,docs=span_scores.split(raw,groups,i)
            self.assertEqual([d['doc_id'] for d in docs],held)
            self.assertTrue(all(set(d)=={'doc_id','sentences'} for d in docs))
            self.assertEqual(len(train),60)
        groups[0][0]=groups[1][0]
        with self.assertRaises(AssertionError):span_scores.split(raw,groups,0)

    def test_targets_and_fixed_nms(self):
        gold=[dict(ner=[[(0,1,'Method'),(0,1,'Task')]])]
        xy=np.array([(0,0,0,1,5),(0,0,0,0,5),(0,0,0,1,8)])
        self.assertEqual(labels(gold,xy).tolist(),[1.,0.,1.])
        self.assertEqual(nms([(0,1,'Method',3.),(0,0,'Method',2.),(0,1,'Task',3.)]),
                         [(0,1,'Method'),(0,1,'Task')])

    def test_span_export_preserves_batch_coordinates(self):
        items=np.array([[0,0,0,0,0],[0,1,1,0,1],[0,1,0,1,1],[0,0,0,2,2]])
        batch=[(None,items,None,[(0,0,3),(0,1,1)])]
        scores=np.arange(40,dtype=np.float32).reshape(4,10)/40
        m=Mock()
        m.return_value.sigmoid.return_value.cpu.return_value.numpy.return_value=scores
        api=SimpleNamespace(torch=SimpleNamespace(no_grad=contextlib.nullcontext,
             autocast=lambda *args,**kw:contextlib.nullcontext(),bfloat16=None),
             batches=lambda rows,flag:[batch],tensors=lambda *args:(None,None,None,None))
        c,z=span_scores.score_batches(api,m,[batch])
        np.testing.assert_array_equal(z,scores)
        self.assertEqual(c.tolist(),[[0,0,0,0],[0,0,0,1],[0,0,1,1],[0,1,2,2]])

    def test_full_prediction_rejects_illegal_inputs(self):
        docs=[dict(doc_id='demo',sentences=[['x','y'],['X']])]
        with tempfile.TemporaryDirectory() as work:
            a=Path(work)/'gp.npz'
            b=Path(work)/'span.npz'
            c=np.array([[0,0,0,0],[0,0,0,1],[0,0,1,1],[0,1,2,2]])
            z=np.full((4,10),-9.,np.float32)
            z[0,5]=z[0,8]=z[1,5]=-4.
            np.savez(a,loc=c,logits=z,labels=sig.LABELS)
            np.savez(b,coords=c,scores=np.zeros_like(z),labels=sig.LABELS,doc_ids=['demo'])
            params=dict(features=sig.NAMES,additional=sig.SUPPORT,threshold=sig.THRESHOLD,
                        floor=sig.GP_FLOOR,penalty=sig.PENALTY,signals=sig.sha(sig.__file__),
                        folds=[dict(holdout=[f'held-{20*i+j}' for j in range(20)]) for i in range(4)],
                        weights={'full':{'cross':np.zeros(22).tolist()}})
            result=apply.compute(docs,a,b,params,dict(selected='cross'))
            row=json.loads(result[0])
            self.assertEqual(row['predicted_ner'],[[[0,0,'Method'],[0,0,'Task'],[0,1,'Method']],[]])
            self.assertEqual(row['predicted_rel'],[[],[]])
            with self.assertRaises(AssertionError):
                apply.compute([dict(docs[0],ner=[[],[]])],a,b,params,dict(selected='cross'))
            for bad in [(0,0,0,0),(0,0,1,2)]:
                badloc=c.copy()
                badloc[1]=bad
                np.savez(a,loc=badloc,logits=z,labels=sig.LABELS)
                with self.assertRaises(AssertionError):apply.complete(docs,a,True)

if __name__=='__main__':unittest.main()
