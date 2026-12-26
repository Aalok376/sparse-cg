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
Per interior row: 27 × (8 B value + 4 B column) + about 32 B of vector and row-pointer traffic = 356 B for 54 flops,
about 0.15 flop/byte. STREAM triad typically reported 24 GB/s; counting the write-allocate read
(32 B per element, not 24) gives about 32 GB/s. Roofline: 0.15 × 32 ≈ 4.9 GFLOP/s. Measured: 4.8.

## Results (laptop, WSL, best of 3, grid 128, n ≈ 2.1 M)
SpMV GFLOP/s:

| Threads | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| CSR | 2.6 | 4.0 | 4.8 | 4.8 | 4.8 |
| Matrix-free | 12.4 | 22.3 | 37.4 | 38.9 | 41.7 |

- CSR saturates at 4 threads, at about 32 GB/s of estimated memory traffic.
- At 12 threads, matrix-free SpMV is 8.7× faster; the full solve is 3.1× faster (1.81 s vs 5.66 s).
- The matrix-free solve stops improving at about 4 threads: SpMV is then only about a third of
  kernel time or less, and the vector updates, which also stream from memory, do not speed up.
- Small grids are much faster (CSR: 18 GFLOP/s at 32³) because the data fits in cache.

## Limits
- Not the HPCG benchmark: HPCG adds a multigrid preconditioner with symmetric Gauss-Seidel.
- Matrix-free works here only because the coefficients follow a fixed pattern.
- Byte counts are estimates, not hardware-counter measurements.
- STREAM readings varied between runs (about 20 to 31 GB/s).
- Flops are nominal (2 per nonzero) in both modes, so GFLOP/s compares useful work.
