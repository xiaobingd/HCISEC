"""Validate the public aggregate without private data."""
import itertools
import json
from pathlib import Path
def validate(result):
    for name,arms in result.items():
        base=arms['ACC']['counts']
        for key,arm in arms.items():
            fa,fr=arm['counts']
            for rows in (arm['users'].values(),arm['fold'],arm['repeat']):
                assert [sum(x[i] for x in rows) for i in range(2)]==[fa,fr]
            a,b,c,d=arm['switches']
            assert [base[0]-a+b,base[1]-c+d]==[fa,fr]
            metrics=[fa/108,fr/12,(fa+fr*9)/216]
            metrics.extend(sum(row[i] for row in arm['users'].values())/10 for i in (2,3,4))
            assert all(abs(x-y)<2e-6 for x,y in zip(metrics,arm['rates']))
        def change(u):
            f,r=arms['ACC']['users'][u][:2]
            g,s=arms['paired42']['users'][u][:2]
            return f-g+9*(r-s)
        d=[change(u) for u in arms['ACC']['users']]
        p=sum(abs(sum(x*y for x,y in zip(sign,d)))>=abs(sum(d)) for sign in itertools.product([-1,1],repeat=len(d)))/2**len(d)
        print(name,'users improved',sum(x>0 for x in d),'two-sided descriptive p',p)
if __name__=='__main__':
    import sys
    validate({k:json.loads((Path(sys.argv[1])/(k+'.json')).read_text(encoding='utf-8')) for k in ('same','held')})
