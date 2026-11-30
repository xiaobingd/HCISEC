import unittest
import numpy as np
from audit_prototypes import prototypes,unit

class PrototypeTests(unittest.TestCase):
 def test_words_are_equally_weighted_despite_window_imbalance(self):
  t=[];users=[];words=[]
  for uid in range(1,11):
   t.extend([[uid,0]]*7+[[uid,10]]);users.extend([uid]*8);words.extend([0]*7+[1])
  p,m=prototypes(np.array(t),np.array(users),np.array(words),np.ones(80,dtype=bool),[0,1]);self.assertTrue(np.all(p[:,1]==5));self.assertTrue(np.all(p[:,0]==np.arange(1,11)))
 def test_invalid_targets_do_not_enter_prototype(self):
  t=[];users=[];words=[];valid=[]
  for uid in range(1,11):
   t.extend([[uid,1],[np.nan,np.nan],[uid,3]]);users.extend([uid]*3);words.extend([0,0,1]);valid.extend([True,False,True])
  p,m=prototypes(np.array(t),np.array(users),np.array(words),np.array(valid),[0,1]);self.assertTrue(np.isfinite(p).all());self.assertTrue(np.all(p[:,1]==2))
 def test_zero_vector_normalization_is_deterministic(self):
  self.assertTrue(np.array_equal(unit(np.zeros((3,39))),np.zeros((3,39))))

if __name__=='__main__':unittest.main()
