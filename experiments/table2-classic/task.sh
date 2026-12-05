#!/bin/bash
set -eu
root="$HOME/symgraft-20261203"
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=42 JULIA_NUM_THREADS=1 PYTHON_JULIACALL_THREADS=1
export JULIA_DEPOT_PATH="$root/.runtime/pysr-depot" PYTHON_JULIAPKG_PROJECT="$root/.runtime/pysr-project"
export PYTHON_JULIAPKG_EXE="$root/.runtime/julia/julia-1.11.7/bin/julia" PYTHON_JULIAPKG_OFFLINE=yes
case "$1" in
  pysr) py="$root/.runtime/python/bin/python";;
  lasgp) py="./las-env/bin/python";;
esac
exec "$py" run.py "$@"
