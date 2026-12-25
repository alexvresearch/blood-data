# What has been checked

This code is tested, not formally proven. Some parts are checked **exhaustively**: every input
within a stated size is compared with a slower, simpler version written separately. Within those
sizes no case is skipped. Beyond them, correctness is expected but not guaranteed.

| Part | Every case within | Cases |
|---|---|---:|
| Views: permute, transpose, slice, select, broadcast | shapes up to 3x3x3, one step, negative positions and steps, valid and invalid | 229,812 |
| The same, two steps in a row | shapes up to 2x2x2 | 1,939,923 |
| Elementwise subtraction with broadcasting | pairs of shapes up to 3x3x3 | 7,225 |
| Folding and summing along an axis | every view one step from shapes up to 3x3x3 | 63,292 |
| Reading and writing one element | shapes up to 3x3x3, indices to one past each end | all |
| Matmul, on `blas.Ref` and on the native BLAS | sizes 0 to 4, five memory layouts per side | 3,125 each |
| Sorting a table, both directions | up to 5 rows of chosen edge-case values, each type | all |
| Inner and left joins | up to 3 rows per side, 5 key values with NaN and both zeros | 24,336 |
| Group-by aggregates | up to 4 rows, two keys, NaN values | all |
| CSV writing and reading back | one or two cells of up to 3 awkward characters | all |
| Decision trees: training fit, first cut, depth limit | every 3-class labelling of a 3x2 grid | 729 |

## Compared with NumPy

`conformance/numpy_cases.txt` holds 15,810 inputs with the answers NumPy 2.5.5 gave, covering 163
operations, NaN, infinities, signed zeros, empty arrays and 1,709 calls that must fail. All agree.
Rearranging, comparing, integer and basic arithmetic must match exactly, down to the sign of zero.
Functions like `exp`, averages and linear algebra must match within a tolerance written on each
line. To rebuild the file: `python conformance/numpy_reference.py > conformance/numpy_cases.txt`.

Eigenvectors, SVD and QR are also checked by multiplying the parts back together. Matrices up to
70x30 have been tried; larger ones have not.

## Everything else

Decimal results are rounded, so models are checked to a tolerance, not exactly. Blood is
pre-alpha and its ownership checker has known gaps, so all of this also rests on the compiler.

## `df` against pandas

`conformance/pandas_reference.py` records answers from pandas 3.1.2, and `conform` replays them:
all 51,474 cases match in names, types and values (floats within the tolerance on each line).

These cases are left out of the recording because `df` differs on purpose:

- Sums and means of floats of 1e16 and more: `df` keeps digits that pandas loses.
- Quantiles next to an infinite value, or of whole numbers beyond 2^62, where pandas gives NaN
  or overflows.
- `rolling` and `expanding` `sem` with infinite values, which pandas leaves out of the deviation
  but counts in the divisor.
- Day 366 of a year without one is an error, not the next 1 January.
- CSV whose rows are all longer than the header is an error, not an index column.
- `floordiv` and `mod` by zero follow pandas' operators (infinity and NaN), not its methods (0).

Regular expressions are recorded from Python 3.13: 88 written patterns and 600 random ones, each
over several texts, with and without case. Backreferences, lookaround, possessive repeats and flags
for a part of a pattern are refused with an error. In return, matching time grows with the length of
the text and never explodes, whatever the pattern.

`to_json` writes every digit of a number, where pandas rounds to 10 decimals, and defaults to
`Records`. `read_json` leaves text as text, like pandas with `dtype=False, convert_dates=False`.

There is no row index. Time zones, categories, nested columns and multi-level column names are not supported.

## `learn` against scikit-learn

`conformance/sklearn_reference.py` records answers from scikit-learn 1.10.0, and `conform` replays
them: all 8,948 cases match, over fitted coefficients, probabilities, labels, scores and refused
input. Each line holds its tolerance: about 1e-9 for direct formulas, 1e-5 to 1e-7 for most
solvers, 1e-4 for `SVC`, and 1e-3 for `SVR` and Huber regression.

Left out of the recording, or loosened, because the original's answer is not exact or not unique:

- `SVR` and `SVC`: scikit-learn keeps kernel values in 32 bits, so its last digits drift. In the two
  cases where we scored both answers on the exact goal, the one here was slightly better.
- Huber regression and ICA runs where scikit-learn stopped before it had settled.
- Trees where two splits are equally good: scikit-learn draws one at random, `learn` takes the
  first column.
- Support vectors of straight and polynomial kernels, where several sets fit equally well.
- `AffinityPropagation`: scikit-learn breaks ties with random noise. Only the 14 of 42 cases where 12
  seeds agree are recorded.
- `Lars` without a limit on its columns, in 4 cases where scikit-learn stopped short of the least
  squares solution. The one here reached it.
- `LocallyLinearEmbedding` when the neighbours fall into separate groups, where many layouts are
  equally good.
- `SplineTransformer` of degree 0, which fails in scikit-learn for values above the last knot.

In two places the recorded answer is not what scikit-learn returns, but a corrected one:

- `GaussianProcessClassifier`: from about 36 rows on, the triangle it keeps can hold leftovers in its
  other half, and these end up in the variance. The recorder clears them first. Untouched,
  scikit-learn's chances differed from ours by up to 0.0001 in our cases.
- `graphical_lasso`: the covariance is recorded as the inverse of scikit-learn's inverse, which is
  more exact than the covariance it returns. Cases where its solver gives up are left out.

`VotingClassifier`, `VotingRegressor` and `DummyClassifier.predict` are checked by hand-made examples,
not against scikit-learn.

Random forests, extra trees, isolation forests, neural networks, k-means++ starts and shuffled splits
draw other random numbers than Python does. They are tested by accuracy on new rows, by repeating
exactly for the same seed, and for networks by comparing slopes with finite differences.

LDA and QDA divide by the number of rows, as scikit-learn 1.10 does; earlier versions did not.
`AgglomerativeClustering` numbers its clusters by first row, which can differ.

## `torch` against PyTorch

`conformance/torch_reference.py` records answers from PyTorch 2.16.0 on the CPU, and `conform` replays them
through `torch` and `torch64`: all 4,901 cases match in both. For most operations a case covers the result and
the gradient of every input. Expected numbers are always PyTorch's in 64 bits; each line holds one
tolerance for 64 bits, mostly 1e-9, and a looser one for 32 bits, mostly 2e-4 and up to 5e-2 for
matrix inverses. Fourteen more recordings from other random seeds, 68,000 cases, also matched in both, apart from one
histogram whose only value lay exactly between two bins and was rounded the other way in 32 bits.

Where the comparison is less than exact:

- `ctc_loss` is compared from the scores before `log_softmax`. PyTorch's own gradient by the log
  probabilities already assumes that a `log_softmax` came before.
- `Muon` is compared with PyTorch's code run in 64 bits. PyTorch rounds to 16 bits inside it.
- PyTorch keeps some constants of `celu` and `hardsigmoid` in 32 bits; the tolerance there is 1e-7.
- `pinverse` and `lstsq` are for matrices of full rank. PyTorch also handles others.
- Dropout, starting values and other random draws cannot match PyTorch's. They are tested by their mean,
  spread and shares.
- safetensors files are tested by writing and reading them here, by loading a real file written by Python's
  `safetensors` library, by hand-made files of the 16 and 64-bit types, and by cutting and damaging files.

To see whether the tests notice mistakes, 41 were planted in `torch` one at a time. The first round
missed ten; two of those change no result, and tests were added for the other eight, which are now caught.
