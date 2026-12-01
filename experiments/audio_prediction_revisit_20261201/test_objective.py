import unittest
import torch
from objective import grouped_huber,Predictor

class Tests(unittest.TestCase):
 def test_weighted_candidate_changes_only_group_weights(self):
  p=torch.zeros(1,39);t=torch.zeros_like(p);mask=torch.tensor([True]);t[:,:7]=2
  self.assertAlmostEqual(float(grouped_huber(p,t,mask,weighted=True)),.375)
  t.zero_();t[:,7:]=2;self.assertAlmostEqual(float(grouped_huber(p,t,mask,weighted=True)),1.125)
 def test_weighted_and_original_models_have_identical_initialization(self):
  states=[]
  for arm in ['P3','P4','P5','W3','W4','W5']:
   torch.manual_seed(43);model=Predictor(arm);states.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
  self.assertTrue(all(torch.equal(states[0],s) for s in states[1:]))
 def test_equal_groups_and_invalid_mask(self):
  p=torch.zeros(2,39,requires_grad=True);t=torch.zeros_like(p);t[0,:7]=2;t[1]=999;mask=torch.tensor([True,False]);loss=grouped_huber(p,t,mask)
  self.assertAlmostEqual(float(loss),.75);loss.backward();self.assertEqual(float(p.grad[1].abs().sum()),0)
 def test_matched_raw_initialization_and_gradient(self):
  hashes=[]
  for a in ['P3','P4','P5']:
   torch.manual_seed(42);m=Predictor(a);hashes.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
  self.assertTrue(torch.equal(hashes[0],hashes[1]) and torch.equal(hashes[0],hashes[2]));x=torch.randn(2,147,20);valid=torch.ones(2,20,dtype=torch.bool);p=m(x,valid);self.assertEqual(tuple(p.shape),(2,39));grouped_huber(p,torch.ones_like(p),torch.tensor([True,True])).backward();self.assertGreater(sum(float(p.grad.abs().sum()) for p in m.backbone.parameters()),0)

if __name__=='__main__':unittest.main()
