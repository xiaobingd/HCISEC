import numpy as np
from extract_acoustics import frame_features,summarize
from clock_mapping import map_receptive_centers

def run():
 fs=16000;t=np.arange(32000)/fs;voice=(np.sin(2*np.pi*120*t)+.3*np.sin(2*np.pi*240*t)).astype('float32');wave=np.r_[np.zeros(6400,dtype='float32'),voice,np.zeros(9600,dtype='float32')]
 a=frame_features(wave);b=frame_features(wave*.1)
 x,valid,count=summarize(a[1],a[2],a[3],a[4],np.ones(len(a[0]),dtype=bool));y,valid2,count2=summarize(b[1],b[2],b[3],b[4],np.ones(len(b[0]),dtype=bool))
 assert valid and valid2 and count==count2 and abs(np.exp(x[0])-120)<3 and np.allclose(x,y,atol=2e-4)
 empty,ok,_=summarize(a[1],np.zeros_like(a[2]),a[3],a[4],np.ones_like(a[2]));assert not ok and np.isnan(empty).all()
 segments=[dict(pcm_start=0,pcm_end=48000,intercept=10.,slope=1/fs)];host,regions=map_receptive_centers(a[0]*fs,799.5,segments)
 assert host.ndim==1 and regions.ndim==2 and regions.shape[1]==2 and np.isfinite(host).any()
 print('PASS:120Hz recovery;gaininvariant pitch/spectrum;invalidfeaturesNaN;clockintervals handled separately from framemask')

if __name__=='__main__':run()
