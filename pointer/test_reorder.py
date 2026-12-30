"""Synthetic tests for the final CPU vote."""
import unittest,math
import numpy as np
from reorder import rescore,rank

class Tests(unittest.TestCase):
    def setUp(self):
        self.c=np.array([[0,0,2,4,1],[0,0,2,4,0],[0,1,4,4,1],[1,0,2,4,1],[0,0,5,5,1]],dtype='<i4')
        self.q=np.array([.4,.4,.4,.6,.4])
        self.g=np.array([[0,0,4,4,1],[0,0,3,4,1]],dtype='<i4')
    def test_only_one_boost(self):
        z=rescore(self.c,self.q,self.g)
        self.assertAlmostEqual(math.log(z[0]/(1-z[0]))-math.log(.4/.6),.50)
        np.testing.assert_array_equal(z[1:],self.q[1:])
        np.testing.assert_array_equal(z,rescore(self.c,self.q,self.g[:1]))
    def test_ties(self):
        x=np.array([.4,.1,.1,.4,.4])
        self.assertEqual(rank.select(self.c,x,self.q).tolist(),[True,True,False,True,False])
    def test_budget(self):
        z=rescore(self.c,self.q,self.g)
        baseline=np.array([.2,.41,.3,.45,.21])
        self.assertEqual(rank.select(self.c,baseline,z).tolist(),[True,False,False,True,False])
    def test_empty(self):
        np.testing.assert_array_equal(rescore(self.c,self.q,self.g[:0]),self.q)
        self.assertEqual(rescore(self.c[:0],self.q[:0],self.g).shape,(0,))
if __name__=="__main__":unittest.main()
