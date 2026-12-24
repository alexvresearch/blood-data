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
| torch train step 256x64x64 | 5.67 | 4.20 |  |
| array matmul 500x500 (Accelerate) | 0.60 | 0.31 |  |
| torch train step 256x64x64 (Accelerate) | 0.15 | 0.09 |  |

Notes:

- `sum` beats the C loop because C must add in strict order, while `arr` keeps four running
  totals. Results can differ from a strict left-to-right sum in the last digits.
- `blas.Ref` is Blood's reference matmul. On macOS, provide `blas.cblas.Sys` and
  `blas.cblas.Live` to use Accelerate, which may use more than one thread.

## Against NumPy

NumPy 2.5.5 on one thread, same machine and sizes, median of 31 runs in milliseconds. The data
is random in both but not the same.

| Case | `arr` | NumPy |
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

## Against pandas

pandas 3.1.2, same machine and the same data (1M rows unless noted), median of up to 7 runs in
milliseconds. Both gave the same answers. To repeat: `python bench/pandas_bench.py DIR`, then
`bench frames DIR`.

| Case | `df` | pandas |
|---|---:|---:|
| read_csv 200k x 7 | 24.87 | 38.34 |
| to_csv 200k x 7 | 44.98 | 207.14 |
| filter rows | 3.64 | 2.13 |
| sort by float | 57.19 | 107.16 |
| sort by text | 145.73 | 209.12 |
| sort by two columns | 110.20 | 228.98 |
| group mean, 1000 int keys | 4.88 | 4.14 |
| group sum, text key | 9.35 | 26.73 |
| group sum, two keys | 13.76 | 14.91 |
| group median | 10.12 | 11.53 |
| group std | 4.98 | 4.06 |
| merge 1M x 1000 | 21.86 | 5.32 |
| pivot_table | 15.81 | 36.11 |
| value_counts, text | 7.77 | 31.03 |
| drop_duplicates, large ints | 23.09 | 6.56 |
| describe | 18.04 | 32.22 |
| median | 3.44 | 9.38 |
| rank | 48.25 | 103.10 |
| fillna | 0.68 | 0.59 |
| cumsum | 1.54 | 3.69 |
| rolling mean 100 | 2.68 | 4.96 |
| rolling max 100 | 2.18 | 11.90 |
| rolling std 100 | 16.70 | 10.72 |
| rolling median 100 | 158.06 | 156.96 |
| ewm mean | 4.04 | 3.71 |
| text upper | 23.94 | 51.04 |
| text contains | 7.96 | 41.15 |
| to_datetime | 26.93 | 74.39 |
| dt month | 6.91 | 2.71 |
| resample to days | 7.92 | 10.39 |
| corr | 7.55 | 3.37 |
| text matches a pattern | 147.90 | 108.34 |
| extract by pattern | 248.26 | 387.25 |
| replace by pattern | 228.28 | 233.08 |

`merge` and `drop_duplicates` are slower because `df` copies every text cell of the result.

## Against scikit-learn

scikit-learn 1.10.0, same machine and the same data (20,000 rows of 20 columns unless noted), median
of up to 7 runs in milliseconds, default options. `learn` uses one thread; scikit-learn uses
several where it can, most of all in nearest neighbours. To repeat: `python bench/sklearn_bench.py
DIR`, then `bench models DIR`.

| Case | `learn` | scikit-learn |
|---|---:|---:|
| StandardScaler | 0.85 | 1.48 |
| LinearRegression | 4.02 | 2.42 |
| Ridge | 0.98 | 0.76 |
| Lasso | 2.93 | 0.99 |
| LogisticRegression, 2 classes | 10.84 | 3.31 |
| LogisticRegression, 4 classes | 75.51 | 26.13 |
| GaussianNB | 2.12 | 4.20 |
| LinearDiscriminantAnalysis | 3.95 | 6.03 |
| KNeighborsClassifier, 2000 rows | 155.27 | 13.52 |
| DecisionTreeClassifier | 166.95 | 194.07 |
| DecisionTreeRegressor | 150.25 | 146.19 |
| RandomForestClassifier, 20 trees | 648.43 | 822.68 |
| GradientBoostingRegressor, 20 trees | 1348.92 | 1401.53 |
| SVC, 2000 rows | 60.38 | 70.43 |
| SVR, 2000 rows | 96.94 | 142.23 |
| KMeans, 4 clusters | 4.67 | 6.00 |
| DBSCAN, 2000 rows | 5.88 | 3.30 |
| AgglomerativeClustering, 2000 rows | 44.93 | 24.94 |
| GaussianMixture, 4 components | 136.97 | 65.53 |
| PCA | 0.77 | 0.39 |
| roc_auc_score | 1.42 | 2.94 |
| silhouette_score, 2000 rows | 12.28 | 18.24 |

Both sides gave the same results to the digits compared, with three exceptions. Logistic regression stops at
scikit-learn's default tolerance there and at the exact answer here. The Gaussian mixture is cut
off after 10 rounds from different starting weights. Random forests draw different random numbers.

## Against PyTorch

PyTorch 2.16.0 on the CPU, same machine and the same data, 32-bit floats, median of 15 runs in milliseconds.
`torch` uses one thread, apart from matrix products, which both sides give to Apple's Accelerate. To
repeat: `python bench/torch_bench.py 1`, then `bench tensors`.

| Case | `torch` | PyTorch, 1 thread | PyTorch, all threads |
|---|---:|---:|---:|
| add, 1000x1000 + 1000 | 0.53 | 0.08 | 0.08 |
| exp, 1M | 1.98 | 0.71 | 0.27 |
| gelu, 1M | 5.78 | 0.45 | 0.17 |
| softmax, 1000x1000 | 1.80 | 1.08 | 0.36 |
| sum over rows, 1000x1000 | 0.08 | 0.04 | 0.07 |
| permute, 100x100x100 | 0.58 | 0.57 | 0.19 |
| sort, 1M | 86.21 | 40.31 | 40.31 |
| matmul, 512x512 | 0.11 | 0.11 | 0.11 |
| conv2d 3x3, 16x32x32x32 | 3.65 | 1.28 | 0.61 |
| max_pool2d, 32x32x64x64 | 9.34 | 6.64 | 2.02 |
| layer_norm, 1000x1000 | 0.35 | 0.22 | 0.10 |
| cross_entropy, 10000x100 | 1.94 | 0.96 | 0.42 |
| MLP step, 784-256-10, batch 128, Adam | 0.69 | 0.53 | 1.30 |
| CNN step, 2 conv layers, batch 32 | 6.27 | 3.80 | 3.08 |
| LSTM step, 32 steps, hidden 64 | 3.43 | 2.51 | 6.32 |
| Transformer layer step, 16x64x128 | 7.47 | 4.66 | 5.19 |

The steps include the gradients, and for the first two networks Adam. PyTorch is faster at almost
everything: its loops use hand-written vector code, while `gelu`, `exp` and pooling here handle one
element at a time. Results without random starting weights agreed.
