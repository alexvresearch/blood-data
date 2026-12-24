# blood-data

Unofficial data and numeric libraries for the [Blood](https://blood-lang.org) language.
Early days: Blood is pre-alpha, and so is this.

| Folder | Package | What it does |
|---|---|---|
| `blood-array` | `nd` | A port of NumPy's core: `f64`, `f32`, `i64` and `bool` arrays, zero-copy views, about 200 functions, `linalg` |
| `blood-frame` | `df` | Typed tables: CSV, filter, sort, group-by, inner and left joins |
| `blood-learn` | `learn` | Linear, ridge and logistic regression, decision trees, PCA, nearest neighbours, scaling, metrics |
| `blood-tensor` | `tensor` | Automatic gradients, cross-entropy, SGD and Adam |

```sh
blood check
blood test
```

```blood
let f = df.read_csv(text)?
let x = f.to_array(["size", "rooms"])?
let y = f.numbers("price")?
let model = learn.fit_linear(x, y)?
let guesses = model.predict(x)?
```

Blood has no operator overloading for library types, so it is `a.add(b)`, not `a + b`.

## Coming from NumPy

Names and rules follow NumPy: negative axes and indices, `start:stop:step` slices, broadcasting,
NaN handling, `ddof`. Results are compared with NumPy 2.5.5 in `conformance`.

| NumPy | `nd` |
|---|---|
| `a + b`, `a[::-1]`, `a[:, 1]` | `a.add(b)`, `a.view().flip(0)`, `a.view().select(1, 1)` |
| `a.sum(axis=-1)`, `a.std(ddof=1)` | `a.sum_axis(-1)`, `a.std(1)` |
| `a.astype(np.float32)` | `let b: nd.Array<f32> = a.astype()` |
| `np.linalg.solve(a, b)` | `nd.solve(a, b)` |
| `np.where(c, a, b)` | `nd.where_(c.view(), a.view(), b.view())` |

On purpose, `take` always checks its positions, and the mean of nothing is an error, not NaN.
Not ported: complex numbers, other integer sizes, `fft`, `einsum`, the general `eig`, string and
date arrays, writing through a view, and most of `numpy.random`.

## Limits

What has and has not been checked is in [CORRECTNESS.md](CORRECTNESS.md).

- CPU only. Tables, models and tensors still use `f64` throughout.
- Matmul uses whichever `blas.Blas` you provide; `blas.Ref` is a slow
  reference version, so use `blas.cblas` for real work.
- Missing numbers are NaN, so an integer column with gaps becomes `f64`.
- Joins match on one column. There are no random forests.
- Everything except an external BLAS runs on one thread. Timings are in [BENCHMARKS.md](BENCHMARKS.md).

## License

[MIT](LICENSE)
