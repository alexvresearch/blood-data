# blood-data

Unofficial data and numeric libraries for the [Blood](https://blood-lang.org) language.
Early days: Blood is pre-alpha, and so is this.

| Folder | Package | What it does |
|---|---|---|
| `blood-array` | `nd` | N-dimensional `f64` arrays: zero-copy views, broadcasting, reductions, matmul |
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

## Limits

What has and has not been checked is in [CORRECTNESS.md](CORRECTNESS.md).

- `f64` on the CPU only. There is no GPU support.
- Matmul uses whichever `blas.Blas` you provide; `blas.Ref` is a slow
  reference version, so use `blas.cblas` for real work.
- Missing numbers are NaN, so an integer column with gaps becomes `f64`.
- Joins match on one column. There are no random forests, and `linalg` is not public.
- Everything except an external BLAS runs on one thread. Timings are in [BENCHMARKS.md](BENCHMARKS.md).
