set -e
export MALLOC_ARENA_MAX=2
nice -n 10 python -u train78.py
nice -n 10 python -u eval78.py
