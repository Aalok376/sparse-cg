"""Run thread scaling and problem-size sweeps; write results.csv and results.png."""
import csv, os, subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run_once(grid, mode, threads):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="close", OMP_PLACES="cores")
    out = subprocess.check_output(["./cg", str(grid), mode], env=env, text=True)
    return next(csv.DictReader(out.splitlines()))

def run(*args):
    return min((run_once(*args) for _ in range(3)), key=lambda r: float(r["seconds"]))

cores = os.cpu_count()
threads = sorted({t for t in (1, 2, 4, 8, 16, 32) if t <= cores} | {cores})
grids = [16, 32, 64, 96, 128, 160]
scale = [run(128, m, t) for m in ("csr", "free") for t in threads]
size = [run(g, m, cores) for m in ("csr", "free") for g in grids]

with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=scale[0].keys())
    w.writeheader(); w.writerows(scale + size)

panels = 2 if len(threads) > 1 else 1
fig, axes = plt.subplots(1, panels, figsize=(5.5 * panels, 4), squeeze=False)
ax = list(axes[0])
plots = ([(scale, "threads")] if panels == 2 else []) + [(size, "grid")]
for mode in ("csr", "free"):
    for a, (data, key) in zip(ax, plots):
        d = [r for r in data if r["mode"] == mode]
        a.plot([int(r[key]) for r in d], [float(r["spmv_gflops"]) for r in d], "o-", label=mode)
if panels == 2:
    ax[0].set(xlabel="threads (grid 128)", ylabel="SpMV GFLOP/s", title="Thread scaling")
ax[-1].set(xlabel="grid side g (n = g^3)", ylabel="SpMV GFLOP/s", title=f"Problem size ({cores} threads)")
for a in ax: a.legend(); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results.png", dpi=150)
