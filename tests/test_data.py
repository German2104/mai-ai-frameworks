import unittest

import numpy as np

from src.data import DATA, load


class DatasetTests(unittest.TestCase):
    def test_board_features_groups_and_labels(self):
        X,y,names,groups=load("classification")
        self.assertEqual(X.shape,(958,27))
        self.assertEqual(len(names),27)
        np.testing.assert_array_equal(X.reshape(958,9,3).sum(axis=2),np.ones((958,9)))
        self.assertEqual(np.bincount(y).tolist(),[332,626])
        self.assertEqual(np.unique(groups).size,138)
        x_marks = X[:,::3].astype(bool).reshape(-1,3,3)
        expected = (x_marks.all(axis=1).any(axis=1)|x_marks.all(axis=2).any(axis=1)|
                    np.diagonal(x_marks,axis1=1,axis2=2).all(axis=1)|
                    np.diagonal(x_marks[:,:,::-1],axis1=1,axis2=2).all(axis=1))
        np.testing.assert_array_equal(y,expected)
        for group in np.unique(groups):
            self.assertEqual(np.unique(y[groups==group]).size,1)

    @unittest.skipUnless((DATA/"hitters.local.csv").exists(),"see data/README.md for optional Hitters data")
    def test_historical_hitters(self):
        X,y,names,groups=load("regression")
        self.assertEqual(X.shape,(263,22))
        self.assertEqual((X[0,0],y[0]),(315,475))
        self.assertEqual((float(y.min()),float(y.max())),(67.5,2460.0))
        self.assertNotIn("Salary",names)
        self.assertIsNone(groups)
        np.testing.assert_array_equal(X[:,16:].reshape(-1,3,2).sum(axis=2),np.ones((263,3)))

    def test_invalid_task(self):
        with self.assertRaises(ValueError):
            load("anything else")


if __name__=="__main__":
    unittest.main()
