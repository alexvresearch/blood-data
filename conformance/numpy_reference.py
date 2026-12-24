"""Writes numpy_cases.txt: inputs and the results NumPy gives for them.

Run with NumPy 2.5.5:  python numpy_reference.py > numpy_cases.txt
Each line is: op, element type, parameters, inputs, outputs, relative and absolute tolerance,
separated by tabs. An array is `2x3:v v v v v v`; arrays are separated by `;`. The output `!`
means that NumPy raises an error.
"""
import warnings
import numpy as np

warnings.simplefilter("ignore")
np.seterr(all="ignore")
rng = np.random.default_rng(7)
TYPES = {"f64": np.float64, "f32": np.float32, "i64": np.int64, "bool": np.bool_}


def num(x):
    if isinstance(x, (bool, np.bool_)):
        return "1" if x else "0"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return repr(float(x))


def text(a):
    a = np.asarray(a)
    return "x".join(map(str, a.shape)) + ":" + " ".join(num(x) for x in a.ravel())


def emit(op, kind, params, inputs, f, rtol=0.0, atol=0.0):
    try:
        r = f()
        out = ";".join(text(x) for x in (r if isinstance(r, tuple) else (r,)))
    except (ValueError, IndexError, np.linalg.LinAlgError, ZeroDivisionError):
        out = "!"
    print(op, kind, " ".join(num(p) for p in params), ";".join(text(x) for x in inputs), out, rtol, atol, sep="\t")


SPECIAL = np.array([0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.0, 1e-9, -1e-9, 1e-300, 1e300, 710.0, -745.0, 100.25, np.inf, -np.inf, np.nan])
SHAPES = [(1,), (5,), (8,), (2, 3), (3, 1), (4, 5), (2, 3, 4), (1, 4, 2), (3, 2, 2, 2), (0,), (0, 3), (2, 0, 3)]


def sample(shape, kind, special=False):
    if kind == "i64":
        return rng.integers(-4, 5, shape)
    if kind == "bool":
        return rng.integers(0, 2, shape).astype(bool)
    # Quarters give exact sums and many ties; the rest gives ordinary rounding.
    a = rng.integers(-12, 13, shape) / 4 if rng.integers(2) else rng.normal(size=shape) * 3
    if special and a.size:
        flat = a.reshape(-1)
        flat[rng.integers(0, a.size, max(1, a.size // 4))] = rng.choice(SPECIAL, max(1, a.size // 4))
    return a.astype(TYPES[kind])


# Elementwise functions, on special values and on ordinary ones.
wide = np.concatenate([SPECIAL, rng.normal(size=20) * 5, rng.uniform(-1, 1, 20), rng.uniform(1, 30, 12)])
for name in ("sqrt cbrt exp exp2 expm1 log log2 log10 log1p sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh "
             "arctanh floor ceil trunc rint reciprocal degrees radians negative absolute square sign").split():
    for kind in ("f64", "f32"):
        x = wide.astype(TYPES[kind])
        exact = name in "sqrt floor ceil trunc rint reciprocal negative absolute square sign".split()
        emit(name, kind, [], [x], lambda: getattr(np, name)(x), 0.0 if exact else (4e-15 if kind == "f64" else 5e-7))
for name in "negative absolute square sign".split():
    x = sample((9,), "i64")
    emit(name, "i64", [], [x], lambda: getattr(np, name)(x))
for d in range(4):
    x = wide[np.abs(wide) < 1e200]
    emit("round", "f64", [d], [x], lambda: np.round(x, d))

# Two arrays: every pair of special values, then broadcasting.
g, h = (m.ravel() for m in np.meshgrid(np.append(SPECIAL, [7.0, -7.0, 0.1]), np.append(SPECIAL, [2.0, -2.0, 0.3])))
PAIRS = [((3,), (3,)), ((2, 3), (3,)), ((2, 1), (1, 3)), ((4, 1, 2), (3, 1)), ((), (2, 2)), ((2, 3), (2,)), ((0, 3), (1, 3)), ((2, 0), (3, 0))]
NAMES = {"add": "add", "sub": "subtract", "mul": "multiply", "div": "divide"}
for name in ("add sub mul div maximum minimum power floor_divide remainder hypot arctan2 equal not_equal less greater less_equal greater_equal").split():
    f = getattr(np, NAMES.get(name, name))
    loose = name in ("power", "hypot", "arctan2")
    for kind in ("f64", "f32", "i64"):
        if kind == "i64" and name in ("div", "power", "floor_divide", "remainder", "hypot", "arctan2"):
            continue
        tol = (0.0 if not loose else 4e-15 if kind == "f64" else 5e-7)
        if kind != "i64":
            x, y = g.astype(TYPES[kind]), h.astype(TYPES[kind])
            emit(name, kind, [], [x, y], lambda: f(x, y), tol)
        for s, t in PAIRS:
            x, y = sample(s, kind), sample(t, kind)
            emit(name, kind, [], [x, y], lambda: f(x, y), tol)
for name in ("logical_and", "logical_or", "logical_xor"):
    x, y = sample((4, 5), "bool"), sample((5,), "bool")
    emit(name, "bool", [], [x, y], lambda: getattr(np, name)(x, y))
for kind in ("f64", "f32", "i64"):
    big = np.array([2**62, -(2**63), 3037000500, 5]) if kind == "i64" else wide.astype(TYPES[kind])
    emit("mul", kind, [], [big, big], lambda: big * big)
    x = sample((4, 6), kind, kind != "i64")
    emit("clip", kind, [-1, 2], [x], lambda: np.clip(x, TYPES[kind](-1), TYPES[kind](2)))
    for name in ("isnan", "isfinite", "isinf"):
        emit(name, kind, [], [x], lambda: getattr(np, name)(x))
    for s, t in PAIRS:
        c, x, y = sample(s, "bool"), sample(t, kind), sample(s, kind)
        emit("where", kind, [], [c, x, y], lambda: np.where(c, x, y))
x, y = g, h
emit("isclose", "f64", [], [x, y], lambda: np.isclose(x, y))
emit("isclose", "f64", [], [x, x + 1e-9], lambda: np.isclose(x, x + 1e-9))
for p in range(0, 9):
    x = sample((7,), "i64")
    emit("int_power", "i64", [p], [x], lambda: x**p)

# Reductions over everything and over every axis, counted from both ends.
FLAT = "sum prod min max argmin argmax mean var std median ptp count_nonzero nansum nanmean nanvar nanmedian nanmin nanmax".split()
AXIS = "sum prod min max argmin argmax mean var std median nansum nanmean cumsum cumprod".split()
for shape in SHAPES:
    for kind in ("f64", "f32", "i64"):
        for special in ((False, True) if kind == "f64" else (False,)):
            x = sample(shape, kind, special)
            if special:
                x = np.where(np.abs(x) > 1e200, 2.0, x)
            tol = 2e-6 if kind == "f32" else 1e-13
            for name in FLAT:
                if x.size == 0 and name in ("mean", "median", "var", "std"):
                    continue  # NumPy warns and returns NaN.
                exact = name in ("min", "max", "argmin", "argmax", "count_nonzero", "nanmin", "nanmax") or kind == "i64" and name in ("sum", "prod", "ptp")
                src = x.astype(np.float64) if kind == "f32" and name in ("mean", "var", "std", "median", "nansum", "nanmean", "nanvar", "nanmedian") else x
                emit(name, kind, [], [x], lambda: getattr(np, name)(src), 0 if exact else tol, 0 if exact else tol)
            for axis in range(-len(shape) - 1, len(shape) + 1):
                for name in AXIS:
                    if 0 in shape and name in ("mean", "median", "var", "std", "nanmean", "argmin", "argmax", "min", "max"):
                        continue  # Tested by hand: the rules for empty lanes differ by function.
                    exact = name in ("min", "max", "argmin", "argmax") or kind == "i64" and name in ("sum", "prod", "cumsum", "cumprod")
                    src = x.astype(np.float64) if kind == "f32" and name in ("mean", "var", "std", "median", "nansum", "nanmean") else x
                    op = name if name.startswith("cum") else name + "_axis"
                    emit(op, kind, [axis], [x], lambda: getattr(np, name)(src, axis=axis), 0 if exact else tol, 0 if exact else tol)
                for d in range(4):
                    if kind == "f64" and not special and x.size:
                        emit("var_ddof", kind, [axis, d], [x], lambda: np.var(x, axis=axis, ddof=d), tol, tol)
            for axis in range(-len(shape), len(shape)):
                for name in ("sort", "argsort"):
                    emit(name, kind, [axis], [x], lambda: getattr(np, name)(x, axis=axis, kind="stable"))
                for n in range(4):
                    emit("diff", kind, [n, axis], [x], lambda: np.diff(x, n, axis), 0 if kind == "i64" else tol, 0 if kind == "i64" else tol)
                for by in (-7, -1, 0, 2, 9):
                    emit("roll", kind, [by, axis], [x], lambda: np.roll(x, by, axis))
                for r in range(3):
                    emit("repeat", kind, [r, axis], [x], lambda: np.repeat(x, r, axis))
                index = rng.integers(-4, 4, 3)
                # NumPy skips the bounds check for some empty arrays; the port never does.
                if x.size:
                    emit("take", kind, [axis], [x, index], lambda: np.take(x, index, axis))
                for sections in range(1, 5):
                    emit("array_split", kind, [sections, axis], [x], lambda: tuple(np.array_split(x, sections, axis)))
                if special:
                    continue  # Moving elements does not depend on their values.
                y = sample(shape, kind)
                emit("concatenate", kind, [axis], [x, y, x], lambda: np.concatenate([x, y, x], axis))
                emit("flip", kind, [axis], [x], lambda: np.flip(x, axis))
                for other in range(-len(shape), len(shape)) if kind == "i64" else ():
                    emit("moveaxis", kind, [axis, other], [x], lambda: np.moveaxis(x, axis, other))
                    emit("swapaxes", kind, [axis, other], [x], lambda: np.swapaxes(x, axis, other))
                for _ in range(12):
                    a, b = (int(v) for v in rng.integers(-7, 8, 2))
                    c = int(rng.choice([-3, -2, -1, 1, 2, 3]))
                    cut = [slice(None)] * len(shape)
                    cut[axis] = slice(a, b, c)
                    emit("slice", kind, [axis, a, b, c], [x], lambda: x[tuple(cut)])
            for axis in range(-len(shape) - 2, len(shape) + 2):
                emit("stack", kind, [axis], [x, x], lambda: np.stack([x, x], axis))
                emit("expand_dims", kind, [axis], [x], lambda: np.expand_dims(x, axis))
            emit("squeeze", kind, [], [x], lambda: np.squeeze(x))
            emit("unique", kind, [], [x], lambda: tuple(np.unique(x, return_index=True, return_inverse=True, return_counts=True)))
            emit("argwhere", kind, [], [x], lambda: np.argwhere(x))
            emit("flatnonzero", kind, [], [x], lambda: np.flatnonzero(x))
            for reps in ([2], [1, 3], [2, 1, 2], [0]):
                emit("tile", kind, reps, [x], lambda: np.tile(x, reps))
            m = sample(shape, "bool")
            emit("compress", kind, [], [x, m], lambda: x[m])
            w = [int(v) for v in rng.integers(0, 3, 2 * len(shape))]
            emit("pad", kind, w, [x], lambda: np.pad(x, list(zip(w[::2], w[1::2])), constant_values=TYPES[kind](7)))
            for to in ("f64", "f32", "i64", "bool"):
                if np.isfinite(x).all():
                    emit("astype_" + to, kind, [], [x], lambda: x.astype(TYPES[to]))
            if len(shape) == 2:
                for k in range(-5, 6):
                    emit("diagonal", kind, [k], [x], lambda: np.diagonal(x, k) if -shape[0] <= k <= shape[1] else np.zeros(0, x.dtype))
                    emit("tril", kind, [k], [x], lambda: np.tril(x, k))
                    emit("triu", kind, [k], [x], lambda: np.triu(x, k))
                    emit("rot90", kind, [k], [x], lambda: np.rot90(x, k))
                if kind != "i64":
                    continue
                emit("trace", kind, [], [x], lambda: np.trace(x))
for shape in SHAPES:
    x = sample(shape, "bool")
    for axis in range(-len(shape), len(shape)):
        emit("all_axis", "bool", [axis], [x], lambda: np.all(x, axis))
        emit("any_axis", "bool", [axis], [x], lambda: np.any(x, axis))
        emit("sort", "bool", [axis], [x], lambda: np.sort(x, axis))
    emit("all", "bool", [], [x], lambda: np.all(x))
    emit("any", "bool", [], [x], lambda: np.any(x))

# One-dimensional tools.
for n in range(1, 9):
    for kind in ("f64", "i64"):
        a, v = np.sort(sample((n,), kind)), sample((3, 4), kind)
        for right in (0, 1):
            emit("searchsorted", kind, [right], [a, v], lambda: np.searchsorted(a, v, "right" if right else "left"))
        for k in range(-2, 3):
            emit("diag", kind, [k], [a], lambda: np.diag(a, k))
        emit("outer", kind, [], [a, v[0]], lambda: np.outer(a, v[0]))
        emit("meshgrid", kind, [], [a, v[0]], lambda: tuple(np.meshgrid(a, v[0])))
        emit("array_equal", kind, [], [a, a], lambda: np.array_equal(a, a))
    x = sample((n,), "f64")
    for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        emit("quantile", "f64", [q], [x], lambda: np.quantile(x, q))
        emit("percentile_axis", "f64", [q * 100, 0], [x.reshape(n, 1)], lambda: np.percentile(x.reshape(n, 1), q * 100, axis=0), 1e-14, 1e-15)
    xp = np.cumsum(rng.uniform(0.1, 1, n))
    at = np.concatenate([rng.uniform(-1, 6, 6), xp, [np.nan]])
    emit("interp", "f64", [], [at, xp, x], lambda: np.interp(at, xp, x), 1e-13, 1e-13)
    emit("gradient", "f64", [0.5], [x], lambda: np.gradient(x, 0.5), 1e-14, 1e-14)
    emit("trapezoid", "f64", [0.5], [x], lambda: np.trapezoid(x, dx=0.5), 1e-14, 1e-14)
    w = rng.uniform(0.1, 1, n)
    emit("average", "f64", [], [x, w], lambda: np.average(x, weights=w), 1e-13, 1e-14)
    c = np.abs(sample((n + 3,), "i64"))
    for m in (0, 3, 9):
        emit("bincount", "i64", [m], [c], lambda: np.bincount(c, minlength=m))
    for bins in (1, 3, 10):
        for y in (x, rng.normal(size=40 * n), np.full(n, 2.0), rng.integers(0, 11, 30) / 10):
            emit("histogram", "f64", [bins], [y], lambda: np.histogram(y, bins), 1e-15, 1e-15)
for a, b, n, end in [(0, 1, 5, 1), (0, 1, 5, 0), (2, -3, 7, 1), (1, 1, 3, 1), (0, 1, 1, 1), (0, 1, 0, 1), (-1.5, 9.25, 50, 1), (0, 1, 1, 0)]:
    emit("linspace", "f64", [float(a), float(b), n, end], [], lambda: np.linspace(a, b, n, endpoint=bool(end)))
for a, b, s in [(0, 5, 1), (0, 1, 0.1), (5, 0, -1.5), (0, 5, -1), (1, 1, 1), (-2, 2, 0.75)]:
    emit("arange_step", "f64", [float(a), float(b), float(s)], [], lambda: np.arange(a, b, s, dtype=float), 4e-16, 1e-15)
for a, b, n in [(0, 3, 4), (-2, 2, 9), (1, 1, 2)]:
    emit("logspace", "f64", [float(a), float(b), n], [], lambda: np.logspace(a, b, n), 1e-14)
for a, b, n in [(1, 1000, 4), (-2, -32, 5), (8, 0.5, 5), (-1, 1, 3)]:
    if a * b > 0:
        emit("geomspace", "f64", [float(a), float(b), n], [], lambda: np.geomspace(a, b, n), 1e-14)
for n, m, k in [(3, 3, 0), (3, 5, 1), (5, 3, -2), (2, 2, 4), (0, 3, 0)]:
    emit("eye_at", "f64", [n, m, k], [], lambda: np.eye(n, m, k))

# Products and linear algebra.
for kind in ("f64", "f32", "i64"):
    for s, t in [((3,), (3,)), ((2, 3), (3,)), ((3,), (3, 2)), ((2, 3), (3, 4)), ((2, 3), (2, 3)), ((2, 0), (0, 3)), ((5, 4), (4, 1))]:
        x, y = sample(s, kind), sample(t, kind)
        tol = 0 if kind == "i64" else 1e-6 if kind == "f32" else 1e-13
        emit("dot", kind, [], [x, y], lambda: np.dot(x, y), tol, tol * 10)
        if len(s) == 2 and len(t) == 2:
            emit("kron", kind, [], [x, y], lambda: np.kron(x, y))
for n in range(1, 8):
    for trial in range(6):
        a = rng.normal(size=(n, n)) if trial < 3 else rng.integers(-3, 4, (n, n)).astype(float)
        if trial == 5 and n > 1:
            a[-1] = a[0] * 2  # singular
        ok = np.linalg.cond(a) < 1e6
        tol = 1e-10
        emit("det", "f64", [], [a], lambda: np.linalg.det(a), tol, 1e-10)
        if ok:
            b, c = rng.normal(size=n), rng.normal(size=(n, 3))
            emit("solve", "f64", [], [a, b], lambda: np.linalg.solve(a, b), tol, tol)
            emit("solve", "f64", [], [a, c], lambda: np.linalg.solve(a, c), tol, tol)
            emit("inv", "f64", [], [a], lambda: np.linalg.inv(a), tol, tol)
            emit("slogdet", "f64", [], [a], lambda: tuple(np.linalg.slogdet(a)), tol, tol)
            emit("cond", "f64", [], [a], lambda: np.linalg.cond(a), 1e-8)
            for p in range(-3, 6):
                emit("matrix_power", "f64", [p], [a], lambda: np.linalg.matrix_power(a, p), 1e-7, 1e-7)
        emit("matrix_rank", "f64", [], [a], lambda: np.linalg.matrix_rank(a))
        emit("eigvalsh", "f64", [], [a + a.T], lambda: np.linalg.eigvalsh(a + a.T), 1e-12, 1e-12)
        spd = a @ a.T + np.eye(n)
        emit("cholesky", "f64", [], [spd], lambda: np.linalg.cholesky(spd), 1e-10, 1e-10)
        emit("cholesky", "f64", [], [a - 9 * np.eye(n)], lambda: np.linalg.cholesky(a - 9 * np.eye(n)), 1e-10, 1e-10)
        for i, p in enumerate(("fro", "nuc", 1, 2, np.inf)):
            emit("matrix_norm", "f64", [i], [a], lambda: np.linalg.norm(a, p), 1e-12, 1e-12)
        for m in (n, n + 2, max(1, n - 2)):
            r = rng.normal(size=(m, n)) if trial < 4 else np.outer(rng.normal(size=m), rng.normal(size=n))
            emit("svdvals", "f64", [], [r], lambda: np.linalg.svd(r, compute_uv=False), 1e-12, 1e-12)
            emit("pinv", "f64", [], [r], lambda: np.linalg.pinv(r, rcond=1e-15 if trial < 4 else 1e-10), 1e-8, 1e-8)
            if trial < 4:
                emit("qr", "f64", [], [r], lambda: tuple(np.linalg.qr(r)), 1e-11, 1e-11)
                b = rng.normal(size=(m, 2))
                emit("lstsq", "f64", [], [r, b], lambda: tuple(np.linalg.lstsq(r, b, rcond=None)), 1e-8, 1e-8)
    x = rng.normal(size=(n, 9))
    emit("cov", "f64", [], [x], lambda: np.atleast_2d(np.cov(x)), 1e-12, 1e-13)
    emit("corrcoef", "f64", [], [x], lambda: np.atleast_2d(np.corrcoef(x)), 1e-12, 1e-13)
for m, n in ((40, 40), (70, 30), (25, 60)):
    r = rng.normal(size=(m, n))
    emit("svdvals", "f64", [], [r], lambda: np.linalg.svd(r, compute_uv=False), 1e-12, 1e-12)
    emit("eigvalsh", "f64", [], [r @ r.T], lambda: np.linalg.eigvalsh(r @ r.T), 1e-11, 1e-11)
    emit("matrix_rank", "f64", [], [r[:, :5] @ r[:5, :]], lambda: np.linalg.matrix_rank(r[:, :5] @ r[:5, :]))

# Several NaNs in one lane, and every kind of tie.
for n in range(2, 7):
    for _ in range(6):
        x = rng.choice([np.nan, 0.0, -0.0, 1.0, -np.inf], n)
        emit("argsort", "f64", [0], [x], lambda: np.argsort(x, kind="stable"))
        y = np.where(x == 0, 0.0, x)  # Which zero stands for both is arbitrary.
        emit("unique", "f64", [], [y], lambda: tuple(np.unique(y, return_index=True, return_inverse=True, return_counts=True)))
        for right in (0, 1):
            a = np.sort(x)
            emit("searchsorted", "f64", [right], [a, x], lambda: np.searchsorted(a, x, "right" if right else "left"))
# Values that fall on or next to the edge between two bins.
for bins in range(1, 21):
    edges = np.linspace(-0.7, 1.9, bins + 1)
    x = np.concatenate([edges, np.nextafter(edges[1:], -9), np.nextafter(edges[:-1], 9)])
    emit("histogram", "f64", [bins], [x], lambda: np.histogram(x, bins), 1e-15, 1e-15)
for _ in range(40):
    a, b, n = rng.normal(), rng.normal() * 9, int(rng.integers(2, 12))
    emit("linspace", "f64", [a, b, n, 1], [], lambda: np.linspace(a, b, n))
    x = rng.normal(size=n)
    q = float(rng.uniform())
    emit("quantile", "f64", [q], [x], lambda: np.quantile(x, q))
