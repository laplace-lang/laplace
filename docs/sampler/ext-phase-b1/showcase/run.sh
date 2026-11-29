#!/bin/sh
# B1 showcase runs, one after another on an otherwise idle machine.
#   run.sh <laplace-sample binary> <axon survey project dir> <out dir>
# The project dir has laplace.toml (axon as a path dependency), ex1.json
# and test_reg.json (from ../../ext-phase-a5/axon-survey/axon_data.py), and
# build/ex1.stan, build/ex1b.stan (laplace build ex1.laplace / ex1b.laplace).
set -e  # the first mclmc run fails (see the report); run the rest by hand
LS=$1; P=$2; O=$3; HERE=$(cd "$(dirname "$0")" && pwd)
run() { # name stan sampler extra...
  n=$1; s=$2; k=$3; shift 3
  mkdir -p "$O/$n"
  t0=$(date +%s.%N)
  "$LS" sample "$P/build/$s.stan" --data "$P/ex1.json" --sampler "$k" \
    --seed 1 --output-dir "$O/$n" "$@" > "$O/$n/paths.txt" 2> "$O/$n/err.txt"
  echo "wall $(echo "$(date +%s.%N) - $t0" | bc) s" > "$O/$n/wall.txt"
}
run nuts_a ex1 nuts --chains 4 --warmup 1000 --draws 1000
run nuts_b ex1b nuts --chains 4 --warmup 1000 --draws 1000
run mclmc ex1 "$HERE/ex1_mclmc.lapsampler" --warmup 2000 --draws 10000 --thin 10
# Second attempt (the first failed: L-BFGS did not converge on chain 3).
run mclmc_restart ex1 "$HERE/ex1_mclmc_restart.lapsampler" --warmup 2000 --draws 10000 --thin 10
# Equal gradient budget: NUTS (a) spent 431 gradients per kept draw; the
# same per kept draw for MCLMC (one gradient per step), 1000 kept per chain.
run mclmc_budget ex1 "$HERE/ex1_mclmc_restart.lapsampler" --warmup 2000 --draws 431000 --thin 431
