#!/bin/sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1
exec julia --project=. --threads=1 --gcthreads=1 benchmark_code/hpobench/hpobench.jl "$@"
