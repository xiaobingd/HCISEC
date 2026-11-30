import unittest
import numpy as np
import torch
from objective import choose,prototype_hinge

class ObjectiveTests(unittest.TestCase):
 def test_priority_and_ACC_fallback(self):
  r=np.array([[.4,.6,.5,.45,.1]]);a=np.array([[.9,.95,.1,.2,.0]]);tie=np.array([[0,1,2,3,4]])
  top,selected,priority=choose(r,np.array([0]),tie,a,np.ones_like(r,dtype=bool))
  self.assertEqual(top.tolist(),[[1,2,3]]);self.assertEqual(selected.tolist(),[[2,3]]);self.assertTrue(priority.all())
  _,s,p=choose(r,np.array([0]),tie,a,np.zeros_like(r,dtype=bool));self.assertEqual(s.tolist(),[[1,2]]);self.assertFalse(p.any())
 def test_shared_tie_and_different_identity(self):
  r=np.zeros((1,5));t=np.array([[3,2,0,1,4]]);top,s,_=choose(r,np.array([0]),t);self.assertEqual(top.tolist(),[[3,2,1]]);self.assertEqual(s.tolist(),[[3,2]])
 def test_prototype_gradient_reaches_support_and_query(self):
  torch.manual_seed(1);z=torch.randn(8,5,requires_grad=True);support=torch.tensor([[0,1],[2,3]]);query=torch.tensor([4,5,6,7]);labels=torch.tensor([0,0,1,1]);chosen=torch.tensor([[1],[1],[0],[0]])
  loss,_=prototype_hinge(torch.nn.functional.normalize(z,dim=1),support,query,labels,chosen);loss.backward();self.assertTrue(torch.isfinite(z.grad).all());self.assertGreater(float(z.grad[:4].abs().sum()),0);self.assertGreater(float(z.grad[4:].abs().sum()),0)

if __name__=='__main__':unittest.main()
