set -e
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for i in 5 6 7 8 9 10
do
  /root/miniconda3/bin/python -u resume.py "$i"
  /root/miniconda3/bin/python -u verify_cpu.py "$i" || echo "EVALUATION_FAILED $i"
done
echo TRAINING_DONE