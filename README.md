# blood-data

NumPy, pandas, scikit-learn and PyTorch for the [Blood](https://blood-lang.org) language: the same names, the
same options and, as far as they go, the same answers. Every port is replayed against results
recorded from the original.

| Package | Port of | Recorded answers matched |
|---|---|---:|
| [`arr`](blood-array) | NumPy 2.5.5, core only | 15,810 of 15,810 |
| [`df`](blood-frame) | pandas 3.1.2 | 51,474 of 51,474 |
| [`learn`](blood-learn) | scikit-learn 1.10.0 | 9,046 of 9,046 |
| [`torch`](blood-torch) | PyTorch 2.16.0, on the CPU | 4,906 of 4,906, in single and in double precision |
| [`sci`](blood-scipy) | SciPy 1.18.1 (special, optimize/linprog, integrate, interpolate, fft/signal, ndimage, stats, spatial, sparse) | 1,226 of 1,226 |
| [`llm`](blood-llm) | Decoder-only LLM primitives (BPE, RoPE, GQA, SwiGLU, KV cache, beam search, sampling) | 6 tests |

The ports are unofficial and unfinished; [how much is there](#how-much-is-there) counts what is
missing. Blood itself is pre-alpha.

## Install

```sh
blood pkg add github:alexvresearch/blood-data --branch main --path blood-array --name arr
blood pkg add github:alexvresearch/blood-data --branch main --path blood-frame --name df
blood pkg add github:alexvresearch/blood-data --branch main --path blood-learn --name learn
blood pkg add github:alexvresearch/blood-data --branch main --path blood-torch --name torch
blood pkg add github:alexvresearch/blood-data --branch main --path blood-scipy --name sci
blood pkg add github:alexvresearch/blood-data --branch main --path blood-llm --name llm
```

`df` and `torch` use `arr`, and `learn` uses `arr` and `df`. `torch` works in 32-bit floats;
[`torch64`](blood-torch64) is the same code in 64 bits. `arr` is the small array base for the other packages and is not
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

A network that learns XOR. Tensors live in a `Graph`, which records what was done to them;
`zero_grad` clears the last step and keeps the parameters.

```blood
let g = torch.Graph.new(7)
let net = torch.Sequential { layers: [
    .Linear(torch.Linear.new(mut g, "0", 2, 16)?), .Activation(.Tanh), .Linear(torch.Linear.new(mut g, "2", 16, 2)?),
] }
let opt = torch.Optimizer.new(g.parameters(), .Adam {}, .Some(0.05))?
for _ in 0u64..200 {
    g.zero_grad()
    let x = g.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], [4, 2])?
    let scores = net.forward(mut g, x)?
    let loss = g.cross_entropy(scores, [0, 1, 1, 0])?
    g.backward(loss)?
    opt.step(mut g)?
}
let file = g.state_dict()
```

Parameters have PyTorch's names and layout, and `state_dict` writes the safetensors format. Matrix
products need `provide { blas.Ref }`, or `blas.cblas.Sys` and `blas.cblas.Live` for Apple's fast library.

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
| `x.softmax(-1)`, `a @ b` | `g.softmax(x, -1)?`, `g.matmul(a, b)?` |
| `F.conv2d(x, w, padding=1)` | `g.conv(x, w, .None, torch.Conv { padding: [1] })?` |
| `loss.backward(); opt.step()` | `g.backward(loss)?; opt.step(mut g)?` |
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

## What is in `torch`

- **Tensors:** broadcasting, slicing, gather and scatter, sorting, `einsum`, statistics, linear algebra, with
  gradients
- **Layers:** linear, convolutions and their transposes in one to three dimensions, pooling, batch, layer, group,
  instance and RMS norm, embeddings, RNN, LSTM, GRU, attention, transformers, dropout
- **Losses:** cross entropy, CTC, KL, Huber, triplet, cosine, margin, Poisson, Gaussian and more
- **Training:** 14 optimizers from SGD to Muon, L-BFGS, 12 learning rate schedules, clipping, averaging, starting values, batches
- **Files:** safetensors, reading 64, 32 and both 16-bit floats

There is no GPU support, and no second derivatives.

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
| `torch` matmul, 512x512 | 0.11 | 0.11 |
| `torch` training step, 784-256-10 network | 0.69 | **0.53** |
| `torch` training step, small CNN | 6.3 | **3.8** |
| `torch` transformer layer, forward and back | 7.5 | **4.7** |

Blood runs on one thread here, apart from Apple's matrix library. scikit-learn uses several where it
can; PyTorch was held to one. `torch` is slower than PyTorch at almost everything but matrix products.

## How much is there

Counted by public name with `python conformance/coverage.py missing`, which also lists every name
that is not there yet. A name that counts can still lack some of its options.

| | Ported |
|---|---:|
| NumPy functions | 149 of 389 |
| `numpy.linalg` | 19 of 32 |
| pandas `DataFrame` | 167 of 204 |
| pandas `Series` | 171 of 203 |
| pandas `Series.str` | 57 of 57 |
| pandas `Series.dt` | 36 of 42 |
| scikit-learn estimators | 207 of 207 |
| `sklearn.metrics` | 79 of 79 |
| `torch.nn` layers | 104 of 118 |
| `torch.nn.functional` | 92 of 101 |
| `torch.optim` | 15 of 15 |
| `torch.optim.lr_scheduler` | 15 of 15 |
| `torch.nn.init` | 14 of 14 |
| `torch.Tensor` methods | 302 of 424 |

Some of what is missing makes no sense in Blood, such as plotting, pickling, printing options and
aliases. The larger gaps:

- `arr`: complex numbers, other integer sizes, `einsum`, `fft`, general eigenvalues, most of `numpy.random`
- `df`: a row index and what depends on it, time zones, categories, nested columns, Parquet and Excel
- `learn`: pipelines, sparse tables, SGD, histogram boosting, t-SNE, HDBSCAN, and sample weights
  everywhere but single trees
- `torch`: GPUs, sparse, complex and quantized tensors, second derivatives, SVD and eigenvalues with gradients, hooks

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
