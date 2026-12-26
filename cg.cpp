// Conjugate gradient on a 3D 27-point stencil (the HPCG matrix): CSR vs matrix-free.
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>

// Uninitialised allocation, so the first parallel loop decides page placement (NUMA).
template <class T> using Arr = std::unique_ptr<T[]>;
template <class T> Arr<T> alloc(size_t n) { return Arr<T>(new T[n]); }

struct CSR { int n; long nnz; Arr<long> ptr; Arr<int> col; Arr<double> val; };

CSR build(int g) {
    CSR A; A.n = g * g * g;
    A.ptr = alloc<long>(A.n + 1);
    auto span = [g](int i) { return 1 + (i > 0) + (i < g - 1); };
    A.ptr[0] = 0;
    for (int r = 0; r < A.n; r++)
        A.ptr[r + 1] = A.ptr[r] + (long)span(r % g) * span(r / g % g) * span(r / g / g);
    A.nnz = A.ptr[A.n];
    A.col = alloc<int>(A.nnz); A.val = alloc<double>(A.nnz);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < A.n; r++) {
        int x = r % g, y = r / g % g, z = r / g / g;
        long k = A.ptr[r];
        for (int c = std::max(z - 1, 0); c <= std::min(z + 1, g - 1); c++)
        for (int b = std::max(y - 1, 0); b <= std::min(y + 1, g - 1); b++)
        for (int a = std::max(x - 1, 0); a <= std::min(x + 1, g - 1); a++) {
            int j = (c * g + b) * g + a;
            A.col[k] = j; A.val[k++] = (j == r) ? 26.0 : -1.0;
        }
    }
    return A;
}

void spmv_csr(const CSR& A, const double* x, double* y) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < A.n; r++) {
        double s = 0;
        for (long k = A.ptr[r]; k < A.ptr[r + 1]; k++) s += A.val[k] * x[A.col[k]];
        y[r] = s;
    }
}

// Same operator, no stored matrix: y = 27*x - (sum of x over the 3x3x3 neighbourhood).
void spmv_free(int g, const double* x, double* y) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < g; z++)
    for (int yy = 0; yy < g; yy++)
    for (int xx = 0; xx < g; xx++) {
        int r = (z * g + yy) * g + xx;
        double s = 0;
        if (z > 0 && z < g - 1 && yy > 0 && yy < g - 1 && xx > 0 && xx < g - 1) {
            for (int c = -1; c <= 1; c++)
            for (int b = -1; b <= 1; b++) {
                const double* p = x + r + (c * g + b) * g;
                s += p[-1] + p[0] + p[1];
            }
        } else {
            for (int c = std::max(z - 1, 0); c <= std::min(z + 1, g - 1); c++)
            for (int b = std::max(yy - 1, 0); b <= std::min(yy + 1, g - 1); b++)
            for (int a = std::max(xx - 1, 0); a <= std::min(xx + 1, g - 1); a++)
                s += x[(c * g + b) * g + a];
        }
        y[r] = 27.0 * x[r] - s;
    }
}

double dot(int n, const double* a, const double* b) {
    double s = 0;
    #pragma omp parallel for reduction(+:s) schedule(static)
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

// y = a*x + b*y
void axpby(int n, double a, const double* x, double b, double* y) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) y[i] = a * x[i] + b * y[i];
}

// STREAM triad: the memory bandwidth ceiling of this machine, in GB/s.
double stream_triad() {
    const int n = 20'000'000;
    auto a = alloc<double>(n), b = alloc<double>(n), c = alloc<double>(n);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { a[i] = 0; b[i] = 1; c[i] = 2; }
    double best = 1e30;
    for (int rep = 0; rep < 8; rep++) {
        double t = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
        best = std::min(best, omp_get_wtime() - t);
    }
    volatile double sink = a[n / 2]; (void)sink;
    return 24.0 * n / best / 1e9;
}

int main(int argc, char** argv) {
    int g = argc > 1 ? std::atoi(argv[1]) : 128;
    bool free_mode = argc > 2 && argv[2][0] == 'f';
    if (g < 2 || g > 400) { std::fprintf(stderr, "usage: %s [grid 2..400] [csr|free]\n", argv[0]); return 1; }

    double bw = stream_triad();
    CSR A{};
    if (!free_mode) A = build(g);
    int n = g * g * g;
    auto x = alloc<double>(n), b = alloc<double>(n), r = alloc<double>(n),
         p = alloc<double>(n), q = alloc<double>(n), one = alloc<double>(n);
    auto apply = [&](const double* in, double* out) {
        if (free_mode) spmv_free(g, in, out); else spmv_csr(A, in, out);
    };
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) { one[i] = 1; x[i] = 0; }
    apply(one.get(), b.get());                 // b = A*1, so the exact answer is all ones
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) r[i] = p[i] = b[i];

    double t_spmv = 0, t_dot = 0, t_axpy = 0, t;
    auto tick = [&] { t = omp_get_wtime(); };
    auto tock = [&](double& acc) { acc += omp_get_wtime() - t; };
    double rr = dot(n, r.get(), r.get()), r0 = std::sqrt(rr);
    int it = 0;
    for (; it < 500 && std::sqrt(rr) > 1e-9 * r0; it++) {
        tick(); apply(p.get(), q.get());                 tock(t_spmv);
        tick(); double pq = dot(n, p.get(), q.get());    tock(t_dot);
        double alpha = rr / pq;
        tick(); axpby(n, alpha, p.get(), 1.0, x.get());
                axpby(n, -alpha, q.get(), 1.0, r.get()); tock(t_axpy);
        tick(); double rr_new = dot(n, r.get(), r.get()); tock(t_dot);
        tick(); axpby(n, 1.0, r.get(), rr_new / rr, p.get()); tock(t_axpy);
        rr = rr_new;
    }

    double err = 0;
    #pragma omp parallel for reduction(max:err)
    for (int i = 0; i < n; i++) err = std::max(err, std::fabs(x[i] - 1.0));

    // Nominal flops: 2 per nonzero in SpMV (same count for both modes, for comparison).
    long side = 3L * g - 2, nnz = side * side * side;
    double f_spmv = 2.0 * nnz * it, f_dot = 4.0 * n * it, f_axpy = 6.0 * n * it;
    double total = t_spmv + t_dot + t_axpy;
    // Estimated memory traffic per SpMV, assuming x is read once from DRAM.
    double bytes = free_mode ? 24.0 * n : 12.0 * nnz + 32.0 * n;
    std::printf("mode,grid,threads,iters,error,seconds,gflops,spmv_gflops,dot_gflops,axpy_gflops,spmv_frac,spmv_GBs,stream_GBs\n");
    std::printf("%s,%d,%d,%d,%.2e,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f\n",
        free_mode ? "free" : "csr", g, omp_get_max_threads(), it, err, total,
        (f_spmv + f_dot + f_axpy) / total / 1e9, f_spmv / t_spmv / 1e9, f_dot / t_dot / 1e9,
        f_axpy / t_axpy / 1e9, t_spmv / total, bytes * it / t_spmv / 1e9, bw);
}
