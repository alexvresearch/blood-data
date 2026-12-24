# What has been checked

This code is tested, not formally proven. Some parts are checked **exhaustively**: every input
within a stated size is compared with a slower, simpler version written separately. Within those
sizes no case is skipped. Beyond them, correctness is expected but not guaranteed.

| Part | Every case within | Cases |
|---|---|---:|
| Views: permute, transpose, slice, select, broadcast | shapes up to 3x3x3, one step, valid and invalid | 27,756 |
| The same, two steps in a row | shapes up to 2x2x2 | 389,335 |
| Elementwise subtraction with broadcasting | pairs of shapes up to 3x3x3 | 7,225 |
| Folding and summing along an axis | every view one step from shapes up to 3x3x3 | 19,162 |
| Reading and writing one element | shapes up to 3x3x3, indices to one past each end | all |
| Matmul, on `blas.Ref` and on the native BLAS | sizes 0 to 4, five memory layouts per side | 3,125 each |
| Sorting a table, both directions | up to 5 rows of chosen edge-case values, each type | all |
| Inner and left joins | up to 3 rows per side, 5 key values with NaN and both zeros | 24,336 |
| Group-by aggregates | up to 4 rows, two keys, NaN values | all |
| CSV writing and reading back | one or two cells of up to 3 awkward characters | all |
| Decision trees: training fit, first cut, depth limit | every 3-class labelling of a 3x2 grid | 729 |
| Gradients of add, subtract and multiply | pairs of shapes up to 3x3 | all |

Checked by examples, reference answers or random data instead: regression, PCA, nearest
neighbours, optimizers, and the gradients of every other operation (against finite differences).

Decimal results are rounded, so models are checked to a tolerance, not exactly. Blood is
pre-alpha and its ownership checker has known gaps, so all of this also rests on the compiler.
