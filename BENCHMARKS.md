# Benchmarks

Median of 15 runs in milliseconds, Apple M4 Pro, Blood 0.0.21, one thread, seeded random data.
"First version" is the code before tuning. The C column is a plain loop built with `clang -O3`
that also allocates its output; it is a yardstick, not tuned code.

```sh
blood build bench.main --release -o /tmp/bench && /tmp/bench       # everything
/tmp/bench 12 18                                                   # only these cases
```

| Case | First version | Now | C loop |
|---|---:|---:|---:|
| array add 1000x1000 | 1.36 | 0.26 | 0.23 |
| array add row broadcast | 1.02 | 0.20 | 0.15 |
| array add transposed | 1.15 | 1.03 | 0.56 |
| array scale | 0.76 | 0.21 | 0.14 |
| array sum | 0.55 | 0.17 | 0.55 |
| array max | 1.41 | 0.36 | 0.49 |
| array sum_axis 0 | 0.62 | 0.13 | 0.12 |
| array sum_axis 1 | 0.60 | 0.15 | 0.43 |
| array matmul 500x500 | 86.69 | 93.27 | 15.59 |
| frame read_csv 100k x 3 | 4.85 | 5.15 |  |
| frame to_csv 100k x 3 | 3.97 | 4.10 |  |
| frame group mean 1M, 1000 keys | 5.44 | 5.78 |  |
| frame sort 1M | 188.28 | 27.11 |  |
| frame join 1M x 1000 | 10.42 | 11.91 |  |
| frame filter 1M | 3.83 | 4.18 |  |
| learn linear 100k x 10 | 10.73 | 9.83 |  |
| learn logistic 100k x 10 | 81.02 | 50.24 |  |
| learn pca 100k x 10 | 3.71 | 3.80 |  |
| learn knn 200 x 10k | 128.50 | 4.76 |  |
| tensor train step 256x64x64 | 5.67 | 4.38 |  |
| array matmul 500x500 (Accelerate) | 0.60 | 0.31 |  |
| tensor train step 256x64x64 (Accelerate) | 0.15 | 0.09 |  |

Notes:

- `sum` beats the C loop because C must add in strict order, while `nd` keeps four running
  totals. Results can differ from a strict left-to-right sum in the last digits.
- `blas.Ref` is Blood's reference matmul. On macOS, provide `blas.cblas.Sys` and
  `blas.cblas.Live` to use Accelerate, which may use more than one thread.
