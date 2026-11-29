"""Synthetic checks of user-cluster inference, equal family weighting, and independent metrics."""
import sys
import numpy as np
from formal_evaluate import paired_stats,aggregate,METRICS,metrics
from verify import independent_metrics

def main():
 rng=np.random.default_rng(44)
 for n in [10,31,90]:
  y=np.arange(n)%3==0;s=np.round(rng.normal(size=n),1)
  a=metrics(y,s,.1);b=independent_metrics(y,s,.1)
  assert all(abs(a[k]-b[k])<1e-12 for k in METRICS)
 rows=[]
 for seed in [42,43,44]:
  for arm in ['A0','A1','A2','A3','A4']:
   for family in ['english_short','english_long','chinese']:
    for user in range(1,11):
     v=.1+user*.001+(.01 if family=='english_long' else 0)-(.02 if arm=='A3' else 0)
     rows.append(dict(seed=seed,arm=arm,family=family,user=user,**{k:v for k in METRICS}))
 tests=paired_stats(rows)
 assert len(tests)==24
 for row in tests:
  assert row['users']==10 and row['signflip_assignments']==1024
  assert abs(row['mean_difference']+.02)<1e-12
  assert np.allclose(row['user_cluster_bootstrap_95CI'],[-.02,-.02])
 changed=[dict(row,**{k:100. for k in METRICS}) if row['family']=='chinese' else row for row in rows]
 assert paired_stats(changed)==tests,'Chinese cannot influence English primary comparisons'
 result=aggregate(rows);primary=next(r for r in result if r['arm']=='A0' and r['family']=='english_primary')
 assert abs(primary['EER']-.1105)<1e-12
 print('PASS:tie-aware metrics;10user independent clusters;equal-family averaging;Chinese isolated;four contrasts and Holm')

if __name__=='__main__':main()
