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
| array add 1000x1000 | 1.36 | 0.28 | 0.23 |
| array add row broadcast | 1.02 | 0.21 | 0.15 |
| array add transposed | 1.15 | 1.13 | 0.56 |
| array scale | 0.76 | 0.18 | 0.14 |
| array sum | 0.55 | 0.15 | 0.55 |
| array max | 1.41 | 0.26 | 0.49 |
| array sum_axis 0 | 0.62 | 0.13 | 0.12 |
| array sum_axis 1 | 0.60 | 0.12 | 0.43 |
| array matmul 500x500 | 86.69 | 90.17 | 15.59 |
| frame read_csv 100k x 3 | 4.85 | 5.30 |  |
| frame to_csv 100k x 3 | 3.97 | 4.16 |  |
| frame group mean 1M, 1000 keys | 5.44 | 6.08 |  |
| frame sort 1M | 188.28 | 27.08 |  |
| frame join 1M x 1000 | 10.42 | 14.56 |  |
| frame filter 1M | 3.83 | 4.08 |  |
| learn linear 100k x 10 | 10.73 | 10.11 |  |
| learn logistic 100k x 10 | 81.02 | 50.11 |  |
| learn pca 100k x 10 | 3.71 | 3.77 |  |
| learn knn 200 x 10k | 128.50 | 4.88 |  |
| tensor train step 256x64x64 | 5.67 | 4.20 |  |
| array matmul 500x500 (Accelerate) | 0.60 | 0.31 |  |
| tensor train step 256x64x64 (Accelerate) | 0.15 | 0.09 |  |

Notes:

- `sum` beats the C loop because C must add in strict order, while `nd` keeps four running
  totals. Results can differ from a strict left-to-right sum in the last digits.
- `blas.Ref` is Blood's reference matmul. On macOS, provide `blas.cblas.Sys` and
  `blas.cblas.Live` to use Accelerate, which may use more than one thread.

## Against NumPy

NumPy 2.5.5 on one thread, same machine and sizes, median of 31 runs in milliseconds. The data
is random in both but not the same.

| Case | `nd` | NumPy |
|---|---:|---:|
| array add 1000x1000 | 0.28 | 0.20 |
| array add row broadcast | 0.21 | 0.31 |
| array add transposed | 1.13 | 0.52 |
| array scale | 0.18 | 0.13 |
| array sum | 0.15 | 0.12 |
| array max | 0.26 | 0.08 |
| array sum_axis 0 | 0.13 | 0.13 |
| array sum_axis 1 | 0.12 | 0.12 |
| array matmul 500x500 (Accelerate) | 0.31 | 0.53 |

Functions that take a closure (`map`, `zip`, `fold_axis`) and those built on them, such as `exp`
and the comparisons, call it once per element, because Blood 0.0.21 does not inline closures into
generic functions. They have not been tuned.
