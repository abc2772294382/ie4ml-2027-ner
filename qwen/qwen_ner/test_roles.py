import unittest
import numpy as np
from .evidence import Evidence,roles


class Scores(unittest.TestCase):
    def setUp(self):
        self.ev=Evidence.__new__(Evidence)
        self.ev.docs=[0,2]
        self.ev.bounds={(1,1):(1,3)}
        z=np.zeros((6,20,5),np.float32)
        z[3:6,6:8,0]=1
        z[3:6,6,:]=[[1,4,8,0,2],[1,2,3,4,5],[1,3,2,5,0]]
        z[3:6,7,:]=[[1,-1,-2,-3,-4]]*3
        self.ev.z=z

    def test_roles(self):
        r=self.ev.roles(1,1,1,3,3)
        np.testing.assert_allclose(r["inside"],[5,-2])
        np.testing.assert_allclose(r["start"],[3,-2])
        np.testing.assert_allclose(r["end"],[4,-4])
        np.testing.assert_allclose(r["boundary"],[3.5,-3])
        np.testing.assert_allclose(r["path"],[3,-3])
        self.assertEqual(self.ev.score(1,1,1,3,3),3)
        single=self.ev.roles(1,1,2,2,3)
        for name in ["start","end","boundary","path"]:
            np.testing.assert_allclose(single[name],[4,-5])

    def test_guard(self):
        for a in ((0,1,1,2,2),(1,1,0,2,3),(1,1,1,4,3),(1,1,1,3,10),(1,1,1,0,3)):
            with self.assertRaises(ValueError):
                self.ev.roles(*a)
        with self.assertRaises(ValueError):
            roles(np.full((3,2,5),np.nan))
        with self.assertRaises(ValueError):
            roles(np.empty((0,2,5)))
