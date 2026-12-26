set -eu
for k in 2 1; do
 (cd matched_low_k$k
 f=train.py; if [ "$k" = 1 ]; then f=train_original.py; fi
 sed "s/device='cpu'/device='cuda'/" "$f" > gpu_run.py
 python -u gpu_run.py > gpu.log 2>&1
 python -u extract.py > extract.log 2>&1
 python -u score.py > score.log 2>&1
 grep -c '^FIX' score.log)
done