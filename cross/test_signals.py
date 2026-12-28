"""No model or private data needed."""
import tempfile
import unittest
from signals import *

class TestSignals(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)
        self.docs=[{'doc_id':'p','sentences':[['foo','bar'],['FOO']]},
                   {'doc_id':'q','sentences':[['foo']]}]
        loc=np.array([(0,0,0,0),(0,0,0,1),(0,0,1,1),(0,1,2,2),(1,0,0,0)],np.int32)
        z=np.full((5,10),-9.,np.float32)
        z[0,5]=.5;z[1,5]=2.;z[2,3]=-6.;z[3,5]=-4.;z[3,6]=2.;z[4,5]=4.
        s=np.full_like(z,.1)
        s[1,5]=.9;s[0,5]=.6;s[2,9]=.25
        self.gp=self.path/'gp.npz';self.span=self.path/'span.npz'
        np.savez(self.path/'g.npz',loc=loc,logits=z,labels=LABELS)
        np.savez(self.path/'s.npz',coords=loc,scores=s,labels=LABELS,doc_ids=['p','q'])
        compact(self.path/'g.npz',self.docs,self.gp,'gp')
        compact(self.path/'s.npz',self.docs,self.span,'span')

    def tearDown(self):
        self.tmp.cleanup()

    def test_features(self):
        x,coords,z=extract(self.docs,self.gp,self.span)
        small,c,l=extract(self.docs,self.gp)
        np.testing.assert_array_equal(x[:,:20],small)
        np.testing.assert_array_equal(c,coords)
        np.testing.assert_array_equal(z,l)
        self.assertEqual(x.shape,(5,22))
        self.assertEqual(z.tolist(),[2.,.5,2.,-4.,4.])
        self.assertEqual(coords[2,:4].tolist(),coords[3,:4].tolist())
        self.assertNotEqual(coords[2,4],coords[3,4])
        self.assertEqual(x[1,6],1.)
        self.assertAlmostEqual(float(x[1,-1]),.9)
        self.assertAlmostEqual(float(x[1,-2]),.6)
        self.assertAlmostEqual(float(x[1,7]),1/(1+math.exp(4/3)))
        self.assertEqual(x[4,7],0.)
        self.assertEqual(x[4,-1],0.)
        self.assertEqual(x[2,6],0.)
        self.assertGreater(x[3,4],.5)

    def test_rejects_gold_and_misalignment(self):
        with self.assertRaises(AssertionError):extract(list(reversed(self.docs)),self.gp)
        self.docs[0]['ner']=[]
        with self.assertRaises(AssertionError):extract(self.docs,self.gp)

    def test_floors_and_no_overwrite(self):
        with np.load(self.gp) as g: self.assertEqual(g['idx'].tolist(),[0,1,2,3,4])
        with np.load(self.span) as s:self.assertEqual(s['idx'].tolist(),[0,1,2])
        with self.assertRaises(FileExistsError):compact(self.path/'g.npz',self.docs,self.gp,'gp')

if __name__=='__main__':unittest.main()
