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
| Gradients of add, subtract and multiply | pairs of shapes up to 3x3 | all |

## Compared with NumPy

`conformance/numpy_cases.txt` holds 15,810 inputs with the answers NumPy 2.5.5 gave, covering 163
operations, NaN, infinities, signed zeros, empty arrays and 1,709 calls that must fail. All agree.
Rearranging, comparing, integer and basic arithmetic must match exactly, down to the sign of zero.
Functions like `exp`, averages and linear algebra must match within a tolerance written on each
line. To rebuild the file: `python conformance/numpy_reference.py > conformance/numpy_cases.txt`.

Eigenvectors, SVD and QR are also checked by multiplying the parts back together. Matrices up to
70x30 have been tried; larger ones have not.

## Everything else

Checked by examples, reference answers or random data instead: regression, PCA, nearest
neighbours, optimizers, and the gradients of every other operation (against finite differences).

Decimal results are rounded, so models are checked to a tolerance, not exactly. Blood is
pre-alpha and its ownership checker has known gaps, so all of this also rests on the compiler.

## `df` against pandas

`conformance/pandas_reference.py` records answers from pandas 3.1.2, and `conform` replays them:
all 33,812 cases match in names, types and values (floats within the tolerance on each line).

These cases are left out of the recording because `df` differs on purpose:

- Sums and means of floats of 1e16 and more: `df` keeps digits that pandas loses.
- Quantiles next to an infinite value, or of whole numbers beyond 2^62, where pandas gives NaN
  or overflows.
- `rolling` and `expanding` `sem` with infinite values, which pandas leaves out of the deviation
  but counts in the divisor.
- Day 366 of a year without one is an error, not the next 1 January.
- CSV whose rows are all longer than the header is an error, not an index column.
- `floordiv` and `mod` by zero follow pandas' operators (infinity and NaN), not its methods (0).

There is no row index. Text patterns are literal, not regular expressions. Time zones,
categories, nested columns and multi-level column names are not supported.
