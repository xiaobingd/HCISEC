import numpy as np
from run import margin

def test():
 s=np.zeros((2,10));s[0,3]=.9;s[1,0]=.8;s[1,1]=.8;m=margin(s)
 assert m[0,3]==.9 and np.all(m[0,np.arange(10)!=3]==-.9)
 assert m[1,0]==0 and m[1,1]==0 and np.all(m[1,2:]==-.8)
 rng=np.random.default_rng(42);s=rng.normal(size=(8,10));offset=rng.normal(size=(8,1));perm=rng.permutation(10)
 assert np.allclose(margin(s+offset),margin(s))
 assert np.allclose(margin(s[:,perm]),margin(s)[:,perm])
 for row in range(8):
  for target in range(10):assert margin(s)[row,target]==s[row,target]-max(s[row,j] for j in range(10) if j!=target)
 print('PASS:excludeown;ties;query-common-offsetcancel;template permutation;independent directloop')

if __name__=='__main__':test()
