#!/bin/bash

# =========================
# Fixed params
# =========================
S0=36
K=40
T=1.0
M=50

# =========================
# Phase 1: sigma variation
# =========================
r=0.06
N=10000

for sigma in 0.1 0.2 0.3 0.5
do
  python generate_paths.py \
    --S0 $S0 --K $K --r $r --sigma $sigma --T $T --M $M --N $N \
    --seed $RANDOM
done

# =========================
# Phase 2: r variation
# =========================
sigma=0.2
N=10000

for r in 0.01 0.06 0.1
do
  python generate_paths.py \
    --S0 $S0 --K $K --r $r --sigma $sigma --T $T --M $M --N $N \
    --seed $RANDOM
done

# =========================
# Phase 3: noise analysis
# =========================
sigma=0.2
r=0.06

for N in 2000 5000 10000 50000
do
  python generate_paths.py \
    --S0 $S0 --K $K --r $r --sigma $sigma --T $T --M $M --N $N \
    --seed $RANDOM
done

echo "All path files generated."