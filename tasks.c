/* Four benchmark tasks. Each returns the compute time in seconds (setup is not
 * timed) and writes a checksum, so runs with different thread counts can be
 * compared. Build: gcc -O2 -fopenmp -shared -fPIC tasks.c -o libtasks.so -lm */
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Same pseudo-random value for the same index, whatever the thread count. */
static uint32_t noise(uint64_t i) {
    i += 0x9E3779B97F4A7C15ULL;
    i = (i ^ (i >> 30)) * 0xBF58476D1CE4E5B9ULL;
    i = (i ^ (i >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)((i ^ (i >> 31)) >> 32);
}

/* n x n matrix multiplication */
double task_matrix(long n, int threads, double *check) {
    double *a = malloc(n * n * sizeof *a), *b = malloc(n * n * sizeof *b);
    double *c = calloc(n * n, sizeof *c);
    if (!a || !b || !c) { free(a); free(b); free(c); return -1; }
    for (long i = 0; i < n * n; i++) {
        a[i] = noise(i) % 100;
        b[i] = noise(i + n * n) % 100;
        c[i] = 0;
    }
    double t = omp_get_wtime();
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (long i = 0; i < n; i++)
        for (long k = 0; k < n; k++) {
            double x = a[i * n + k];
            for (long j = 0; j < n; j++) c[i * n + j] += x * b[k * n + j];
        }
    t = omp_get_wtime() - t;
    *check = 0;
    for (long i = 0; i < n * n; i++) *check += c[i];
    free(a); free(b); free(c);
    return t;
}

static void merge_sort(uint32_t *v, uint32_t *tmp, long n) {
    if (n <= 32) {
        for (long i = 1; i < n; i++) {
            uint32_t x = v[i];
            long j = i;
            for (; j > 0 && v[j - 1] > x; j--) v[j] = v[j - 1];
            v[j] = x;
        }
        return;
    }
    long m = n / 2;
    #pragma omp task if (n > 50000)
    merge_sort(v, tmp, m);
    #pragma omp task if (n > 50000)
    merge_sort(v + m, tmp + m, n - m);
    #pragma omp taskwait
    long i = 0, j = m, k = 0;
    while (i < m && j < n) tmp[k++] = v[i] <= v[j] ? v[i++] : v[j++];
    while (i < m) tmp[k++] = v[i++];
    while (j < n) tmp[k++] = v[j++];
    memcpy(v, tmp, n * sizeof *v);
}

/* merge sort of n integers */
double task_sort(long n, int threads, double *check) {
    uint32_t *v = malloc(n * sizeof *v), *tmp = malloc(n * sizeof *tmp);
    if (!v || !tmp) { free(v); free(tmp); return -1; }
    for (long i = 0; i < n; i++) { v[i] = noise(i); tmp[i] = 0; }
    double t = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    #pragma omp single
    merge_sort(v, tmp, n);
    t = omp_get_wtime() - t;
    *check = 0;
    for (long i = 0; i < n; i++) {
        if (i && v[i - 1] > v[i]) { *check = -1; break; }
        *check += (double)(v[i] % 1000) * (i % 7);
    }
    free(v); free(tmp);
    return t;
}

/* numerical integration with n steps: computes pi */
double task_integrate(long n, int threads, double *check) {
    double sum = 0, h = 1.0 / n, t = omp_get_wtime();
    #pragma omp parallel for num_threads(threads) reduction(+ : sum) schedule(static)
    for (long i = 0; i < n; i++) {
        double x = (i + 0.5) * h;
        sum += 4.0 / (1.0 + x * x);
    }
    t = omp_get_wtime() - t;
    *check = sum * h;
    return t;
}

/* n reads spread over a 64 MB array: limited by memory, not arithmetic */
double task_memory(long n, int threads, double *check) {
    const long size = 1L << 24;
    uint32_t *v = malloc(size * sizeof *v);
    if (!v) return -1;
    for (long i = 0; i < size; i++) v[i] = noise(i) % 1000;
    uint64_t sum = 0;
    double t = omp_get_wtime();
    #pragma omp parallel for num_threads(threads) reduction(+ : sum) schedule(static)
    for (long i = 0; i < n; i++) sum += v[noise(i) & (size - 1)];
    t = omp_get_wtime() - t;
    *check = (double)sum;
    free(v);
    return t;
}
