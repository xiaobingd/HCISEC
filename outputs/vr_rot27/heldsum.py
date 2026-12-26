import json
for split,arms in json.load(open('k2/metrics.json')).items():
    for arm,d in arms.items():
        if arm=='B0':continue
        k=arm.replace('ACC','B0')
        print('M',split,k,*d['counts'],round(d['rates'][3],5))
        for j in (0,1):
            print('P',split,k,j,*[a[j] for a in d['users'].values()])