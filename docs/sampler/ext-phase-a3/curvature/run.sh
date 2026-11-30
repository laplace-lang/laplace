#!/bin/bash
# usage: curv.sh <outdir>   (from the repo root)
O=$1; mkdir -p $O; B=./target/release/laplace-sample
for s in 1 2 3; do
  for k in laplace-sample/tests/fixtures/smmala_softabs.lapkernel laplace-sample/kernels/mala.lapkernel mala nuts; do
    case $k in *.lapkernel) n=$(basename $k .lapkernel)-lapkernel;; *) n=$k-builtin;; esac
    $B sampler test $k --config docs/sampler/ext-phase-a3/curvature/curv.test.toml --tier report-only --seed $s --no-compare > $O/$n-$s.txt 2>&1 || echo "exit $? $n $s"
  done
done
