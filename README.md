# Conjugate gradient and the memory wall

Solves A x = b for the 3D 27-point stencil matrix used by HPCG, with b = A·1 so the exact answer is all ones.
Two versions of the same operator: **CSR** (stored matrix) and **matrix-free** (recomputed from the stencil).

    make                      # build (g++ with OpenMP)
    ./cg 128 csr              # grid side, mode: csr | free
    make bench                # sweeps; writes results.csv and results.png (needs matplotlib)

## Algorithm
r = b, p = r; repeat: q = Ap, α = (r·r)/(p·q), x += αp, r -= αq, β = (r'·r')/(r·r), p = r + βp.
Stops when the residual has dropped by 1e-9 (or after 500 iterations).

## Why CSR is memory-bound
Per row: 27 × (8 B value + 4 B column) + about 32 B of vector and row-pointer traffic = 356 B for 54 flops,
so about 0.15 flop/byte. Roofline: performance ≤ min(peak compute, 0.15 × bandwidth).
At about 13 GB/s that is about 2 GFLOP/s, however fast the core is.

## Results (1 core, Intel Xeon 2.30 GHz cloud VM, grid 128, n ≈ 2.1 M)
| | CSR | Matrix-free |
|---|---|---|
| SpMV GFLOP/s | ~1.4 | ~10 |
| Solve time | ~17 s | ~4.2 s |
| SpMV share of kernel time | ~87% | ~50% |
| Iterations | 189 | 189 |

STREAM triad measured 13–15 GB/s. Small grids run faster in CSR (3.7 GFLOP/s at g=16) because they fit in cache.

## Limits
- Not the HPCG benchmark: HPCG adds a multigrid preconditioner with symmetric Gauss-Seidel.
- Matrix-free works here only because the coefficients follow a fixed pattern.
- Byte counts are estimates, not hardware-counter measurements.
- Flops are nominal (2 per nonzero) in both modes, so GFLOP/s compares useful work.
- Thread scaling is untested: the machine used has one core.
