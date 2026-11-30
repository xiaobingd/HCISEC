import unittest
import numpy as np
import torch
from correction import Corrector,objective
from prepare import frame_features

class Tests(unittest.TestCase):
 def test_offset_bound_and_gradients(self):
  torch.manual_seed(42);model=Corrector();z=torch.nn.functional.normalize(torch.randn(8,4,192),dim=-1);a=torch.randn(8,4,39);mask=torch.ones(8,4);p,delta,original=model(z,a,mask);self.assertTrue(bool((delta.norm(dim=1)<=.250001).all()));self.assertTrue(torch.allclose(p.norm(dim=1),torch.ones(8),atol=1e-6));objective(p,delta,torch.nn.functional.normalize(torch.randn(8,192),dim=1)).backward();self.assertGreater(sum(float(v.grad.abs().sum()) for v in model.parameters()),0)
 def test_registration_order_is_not_an_identity_cue(self):
  torch.manual_seed(42);m=Corrector().eval();z=torch.randn(2,4,192);a=torch.randn(2,4,39);mask=torch.ones(2,4);order=[2,3,0,1]
  with torch.no_grad():p=m(z,a,mask)[0];q=m(z[:,order],a[:,order],mask[:,order])[0]
  self.assertTrue(torch.allclose(p,q,atol=1e-6))
 def test_paired_input_shuffle_is_not_global_identity_renaming(self):
  torch.manual_seed(42);m=Corrector().eval();z=torch.randn(2,4,192);a=torch.randn(2,4,39);mask=torch.ones(2,4)
  with torch.no_grad():p=m(z,a,mask)[0];q=m(z,a[:,[1,0,3,2]],mask)[0]
  self.assertGreater(float(abs(p-q).max()),1e-7)
 def test_ACF_low_frequency_and_silent_frames_do_not_crash(self):
  t=np.arange(48000)/16000
  for wave in [np.zeros(48000),np.sin(2*np.pi*2*t),np.sin(2*np.pi*120*t)]:
   c,f,v,ratio,period=frame_features(wave.astype('float32'));self.assertEqual(len(c),146);self.assertTrue(np.isfinite(period).all())

if __name__=='__main__':unittest.main()
