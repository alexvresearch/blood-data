# blood-data

NumPy, pandas and scikit-learn for the [Blood](https://blood-lang.org) language: the same names, the
same options and, as far as they go, the same answers. Every port is replayed against results
recorded from the original.

| Package | Port of | Recorded answers matched |
|---|---|---:|
| [`arr`](blood-array) | NumPy 2.5.5, core only | 15,810 of 15,810 |
| [`df`](blood-frame) | pandas 3.1.2 | 51,468 of 51,468 |
| [`learn`](blood-learn) | scikit-learn 1.10.0 | 7,565 of 7,565 |
| [`tensor`](blood-tensor) | none yet: automatic gradients, SGD and Adam | |

The ports are unofficial and unfinished; [how much is there](#how-much-is-there) counts what is
missing. Blood itself is pre-alpha.

## Install

```sh
blood pkg add github:alexvresearch/blood-data --branch main --path blood-array --name arr
blood pkg add github:alexvresearch/blood-data --branch main --path blood-frame --name df
blood pkg add github:alexvresearch/blood-data --branch main --path blood-learn --name learn
```

`df` uses `arr`, and `learn` uses both. `arr` is the small array base for the other packages and is not
growing further; for a wider NumPy, see [blood-numerics](https://github.com/gamenerds/blood-numerics).

## A quick look

```blood
let homes = df.read_csv("city,size,rooms,price\nOslo,50,2,210\nOslo,80,3,320\nRome,60,2,230\nRome,100,4,410\nLima,70,3,300\n")?
let by_city = homes.agg(["city"], [("price", .Mean)])?

let x = homes.to_array(["size", "rooms"])?
let y = homes.numbers("price")?
let model = learn.Ridge { alpha: 0.1 }.fit(x, y)?
let error = learn.mean_absolute_error(y, model.predict(x)?)?

let forest = learn.RandomForestRegressor { n_estimators: 50, max_depth: 4 }.fit(x, y)?
let share = forest.feature_importances()
```

Options are named and have scikit-learn's defaults. `fit` gives back a new value that can
predict, so an unfitted model cannot be used by mistake. Wrong shapes, NaN and
impossible options are errors you can catch.

## Coming from Python

| Python | Blood |
|---|---|
| `a + b`, `a[::-1]`, `a[:, 1]` | `a.add(b)`, `a.view().flip(0)`, `a.view().select(1, 1)` |
| `a.sum(axis=-1)`, `a.std(ddof=1)` | `a.sum_axis(-1)`, `a.std(1)` |
| `np.linalg.solve(a, b)` | `arr.solve(a, b)` |
| `f.sort_values(["k", "w"])` | `f.sort_values(["k", "w"])` |
| `f.groupby("k").v.mean()` | `f.agg(["k"], [("v", .Mean)])` |
| `f.v.rolling(100).mean()` | `f.column("v")?.rolling(100, .Mean)?` |
| `f.s.str.extract(r"(\d+)-(\d+)")` | `f.column("s")?.str_extract("(\\d+)-(\\d+)")?` |
| `Lasso(alpha=0.1).fit(x, y)` | `learn.Lasso { alpha: 0.1 }.fit(x, y)` |
| `SVC(kernel="rbf", gamma=0.2)` | `learn.SVC { kernel: .Some(.Rbf { gamma: 0.2 }) }` |
| `cross_val_score(Ridge(), x, y, cv=5)` | `learn.cross_val_score(x, y, folds) { a, b, c, d => .. }` |

Blood has no operator overloading for library types, so it is `a.add(b)`, not `a + b`.

## What is in `learn`

- **Preparation:** standard, min-max, robust and power scaling, one-hot and ordinal encoding, bins,
  quantiles, polynomial columns, filling gaps (mean, median, nearest neighbours), word counts, tf-idf
- **Linear:** least squares, ridge, lasso, elastic net, logistic, Poisson, gamma, Tweedie, Huber,
  Bayesian ridge, isotonic, matching pursuit, PLS, perceptron, linear SVM
- **Trees:** decision trees, random forests, extra trees, gradient boosting, AdaBoost, isolation forest
- **Kernels and neighbours:** SVC, SVR, one-class SVM, kernel ridge, Gaussian processes, k and
  radius neighbours, outlier factor, kernel density
- **Other classifiers:** five naive Bayes models, LDA, QDA, nearest centroid, label spreading, neural networks
- **Structure:** k-means, DBSCAN, agglomerative, mean shift, Gaussian mixtures, PCA, truncated SVD,
  NMF, ICA, kernel PCA, Isomap, spectral embedding, covariance with shrinkage
- **Judging:** over 60 scores, k-fold, stratified, grouped and time-ordered splits, grid search, column selection

## How fast

Same machine (Apple M4 Pro) and the same data, median milliseconds. These are picks; all cases,
including the ones that lose, are in [BENCHMARKS.md](BENCHMARKS.md).

| Case | Here | Original |
|---|---:|---:|
| `df` read_csv, 200k rows x 7 | 24.9 | 38.3 |
| `df` sort 1M rows by a number | 57.2 | 107.2 |
| `df` group mean, 1M rows | 4.9 | **4.1** |
| `df` merge 1M rows with 1000 | 21.9 | **5.3** |
| `learn` random forest, 20k rows, 20 trees | 648 | 823 |
| `learn` SVC, 2000 rows | 60.4 | 70.4 |
| `learn` gradient boosting, 20 trees | 1,349 | 1,402 |
| `learn` logistic regression, 4 classes | 75.5 | **26.1** |
| `learn` nearest neighbours, 2000 on 20k rows | 155 | **13.5** |

Blood runs on one thread here. scikit-learn uses several where it can.

## How much is there

Counted by public name with `python conformance/coverage.py missing`, which also lists every name
that is not there yet. A name that counts can still lack some of its options.

| | Ported |
|---|---:|
| NumPy functions | 148 of 389 |
| `numpy.linalg` | 19 of 32 |
| pandas `DataFrame` | 133 of 204 |
| pandas `Series` | 141 of 203 |
| pandas `Series.str` | 53 of 57 |
| pandas `Series.dt` | 31 of 42 |
| scikit-learn estimators | 94 of 207 |
| `sklearn.metrics` | 62 of 79 |

Some of what is missing makes no sense in Blood, such as plotting, pickling, printing options and
aliases. The larger gaps:

- `arr`: complex numbers, other integer sizes, `einsum`, `fft`, general eigenvalues, most of `numpy.random`
- `df`: a row index and what depends on it, time zones, categories, nested columns, Parquet and Excel
- `learn`: pipelines, sparse tables, SGD, histogram boosting, t-SNE, HDBSCAN, and sample weights
  everywhere but single trees
- `tensor`: a real port of PyTorch, which comes next

## How it is checked

- `conformance` replays the recorded answers, including calls that must fail. The Python scripts
  that recorded them are next to it.
- Views, matmul, joins and more are also compared with a simpler version on **every** input up to
  a small size: 2.2 million cases for views alone.
- Random models, whose draws cannot match Python's, are tested by how well they predict.

This is testing, not proof. [CORRECTNESS.md](CORRECTNESS.md) says exactly what is covered, and where
the ports differ from the originals on purpose.

```sh
blood check
blood test
```

## License

[MIT](LICENSE)
