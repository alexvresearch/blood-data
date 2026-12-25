"""Records what PyTorch answers, for `conform` to replay. Usage: torch_reference.py [seed] > torch_cases.txt

One case per line, tab-separated: operation, parameters (|), tensors (;) as `2x3:v v v`, the expected
numbers in one flat list or `!` for an error, relative tolerance in double precision, and in single.
Unless noted, the expected numbers are the result followed by the gradient of every tensor for the
loss `sum(result * w)` with uneven weights `w`.
"""
import math
import sys
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
torch.manual_seed(int(sys.argv[1]) if len(sys.argv) > 1 else 20261224)
OUT = []
INF = math.inf


def num(v):
    v = float(v)
    return "nan" if v != v else "inf" if v == INF else "-inf" if v == -INF else repr(v)


def par(p):
    if p is None:
        return "none"
    if isinstance(p, bool):
        return "1.0" if p else "0.0"
    if isinstance(p, (list, tuple)):
        return ",".join(str(int(x)) for x in p)
    if torch.is_tensor(p):
        return ",".join(str(int(x)) for x in p.ravel())
    return num(p) if isinstance(p, (int, float)) else str(p)


def tab(t):
    return "x".join(str(d) for d in t.shape) + ":" + " ".join(num(v) for v in t.detach().ravel())


def uneven(n):
    return torch.tensor([((i * 7) % 11 - 5) / 4 + 0.1 for i in range(n)])


def flat(ts):
    return [float(v) for t in ts for v in t.detach().double().ravel()]


def emit(op, params, tables, want, tol, loose, fixed=()):
    OUT.append("\t".join([op, "|".join(par(p) for p in params), ";".join(("~" if i in fixed else "") + tab(t) for i, t in enumerate(tables)), want, repr(tol), repr(loose)]))


def case(op, params, tables, f, tol=1e-9, loose=2e-4, fixed=()):
    """Tensors numbered in `fixed` are marked with ~ and take no gradient."""
    ts = [t.detach().clone().requires_grad_(i not in fixed) for i, t in enumerate(tables)]
    try:
        out = f(*ts)
        out = list(out) if isinstance(out, (tuple, list)) else [out]
        total = sum((o * uneven(o.numel()).reshape(o.shape)).sum() for o in out if o.is_floating_point())
        if total.requires_grad:
            total.backward()
        grads = [t.grad if t.grad is not None else torch.zeros_like(t) for t in ts]
        want = " ".join(num(v) for v in flat(out + grads))
    except (RuntimeError, ValueError, IndexError):
        want = "!"
    emit(op, params, tables, want, tol, loose, fixed)


def plain(op, params, tables, f, tol=1e-9, loose=2e-4):
    """Expects only the numbers `f` gives."""
    try:
        want = " ".join(num(v) for v in f(*[t.detach().clone() for t in tables]))
    except (RuntimeError, ValueError, IndexError):
        want = "!"
    emit(op, params, tables, want, tol, loose)


def ri(lo, hi):
    return int(torch.randint(lo, hi + 1, ()))


def shape(rank=None, lo=1, hi=4):
    return [ri(lo, hi) for _ in range(ri(0, 4) if rank is None else rank)]


def x_(s, scale=1.0):
    return torch.randn(s) * scale


def pick(v):
    return v[ri(0, len(v) - 1)]


# --- Elements ---
real_line = "neg abs exp exp2 expm1 square sin cos tan atan sinh cosh tanh asinh sinc sigmoid logsigmoid relu relu6 selu gelu silu mish softsign tanhshrink hardsigmoid hardswish erf erfc floor ceil round trunc sign frac".split()
positive = "log log2 log10 log1p sqrt rsqrt reciprocal".split()
unit = "asin acos atanh logit".split()
for name in real_line + positive + unit + ["acosh", "gelu_tanh"]:
    f = (lambda x: F.gelu(x, approximate="tanh")) if name == "gelu_tanh" else getattr(torch, name, None) or getattr(F, name)
    for k in range(6):
        x = x_(shape(), pick([0.3, 1, 4]))
        if name in positive: x = x.abs() + 0.05
        if name in unit: x = torch.rand(shape()) * 0.9 + 0.04
        if name in ("asin", "acos", "atanh") and k % 2: x = x * 2 - 1
        if name == "acosh": x = x.abs() + 1.1
        case(name, [], [x], f, 1e-7 if name == "hardsigmoid" else 1e-9)  # its 1/6 is a single-precision number
    if name in ("relu", "relu6", "abs", "sign", "hardswish", "hardsigmoid", "gelu", "silu", "sigmoid", "logsigmoid", "tanh", "exp", "selu", "mish"):
        case(name, [], [torch.tensor([0.0, 3.0, -3.0, 6.0, 40.0, -40.0])], f, 1e-7 if name == "hardsigmoid" else 1e-9, 1e-3)
for k in range(8):
    x = x_(shape(), 2)
    a = float(torch.rand(()) + 0.1)
    case("leaky_relu", [a], [x], lambda x: F.leaky_relu(x, a))
    case("elu", [a], [x], lambda x: F.elu(x, a))
    case("celu", [a], [x], lambda x: F.celu(x, a), 1e-7)  # PyTorch divides by alpha in single precision
    case("softshrink", [a], [x], lambda x: F.softshrink(x, a))
    case("hardshrink", [a], [x], lambda x: F.hardshrink(x, a))
    case("clamp", [-a, 2 * a], [x], lambda x: torch.clamp(x, -a, 2 * a))
    case("hardtanh", [-a, 2 * a], [x], lambda x: F.hardtanh(x, -a, 2 * a))
    case("softplus", [a * 3, 1.5], [x], lambda x: F.softplus(x, a * 3, 1.5))
    case("threshold", [a, -2.0], [x], lambda x: F.threshold(x, a, -2.0))
    p = pick([2.0, 3.0, 0.5, -1.0, 1.7, 0.0])
    case("pow", [p], [x.abs() + 0.1], lambda x: x ** p)
    case("add_scalar", [a], [x], lambda x: x + a)
    case("div_scalar", [a], [x], lambda x: x / a)
    y = x_(x.shape)
    case("lerp", [a], [x, y], lambda x, y: torch.lerp(x, y, a))
for k in range(8):
    s = shape(ri(2, 4))
    s[1] = 2 * ri(1, 3)
    case("glu", [1], [x_(s)], lambda x: F.glu(x, 1))
    case("prelu", [], [x_(s), torch.rand(s[1])], F.prelu)
    case("prelu", [], [x_(s), torch.rand(1)], F.prelu)
case("glu", [0], [x_([3, 2])], lambda x: F.glu(x, 0))


def broad():
    s = shape(ri(1, 4))
    a = [1 if ri(0, 3) == 0 else d for d in s][ri(0, len(s) - 1) if ri(0, 1) else 0:]
    b = [1 if ri(0, 3) == 0 else d for d in s][ri(0, len(s) - 1) if ri(0, 1) else 0:]
    return a, b


two = dict(add=torch.add, sub=torch.sub, mul=torch.mul, div=torch.div, maximum=torch.maximum, minimum=torch.minimum, pow_tensor=torch.pow, atan2=torch.atan2, remainder=torch.remainder, hypot=torch.hypot)
for name, f in two.items():
    for k in range(14):
        a, b = broad()
        x, y = x_(a), x_(b)
        if name in ("div", "remainder"): y = torch.where(y.abs() < 0.2, torch.tensor(0.7), y)
        if name == "pow_tensor": x = x.abs() + 0.1
        if name in ("maximum", "minimum") and k % 3 == 0: x, y = x.round(), y.round()
        case(name, [], [x, y], f)
    case(name, [], [x_([2, 3]), x_([2, 4])], f)
for k in range(10):
    a, b = broad()
    m = torch.rand(torch.broadcast_shapes(a, b)) < 0.5
    case("where", [m], [x_(a), x_(b)], lambda x, y: torch.where(m, x, y))
    s = shape(ri(1, 3))
    m2 = torch.rand(s) < 0.5
    case("masked_fill", [m2, 7.5], [x_(s)], lambda x: x.masked_fill(m2, 7.5))
    case("masked_select", [m2], [x_(s)], lambda x: x.masked_select(m2))

# --- Shapes ---
for k in range(10):
    s = shape(ri(1, 4))
    x = x_(s)
    r = len(s)
    d, e = ri(-r, r - 1), ri(-r, r - 1)
    order = torch.randperm(r).tolist()
    order = [o - r if ri(0, 1) else o for o in order]
    case("permute", [order], [x], lambda x: x.permute(order))
    case("transpose", [d, e], [x], lambda x: x.transpose(d, e))
    case("movedim", [d, e], [x], lambda x: x.movedim(d, e))
    a, b = sorted((ri(0, r - 1), ri(0, r - 1)))
    case("flatten", [a, b], [x], lambda x: x.flatten(a, b))
    case("reshape", [[-1, s[-1]]], [x], lambda x: x.reshape(-1, s[-1]))
    case("reshape", [[-1, 7]], [x], lambda x: x.reshape(-1, 7))
    case("squeeze", [], [x], lambda x: x.squeeze())
    case("squeeze_dim", [d], [x], lambda x: x.squeeze(d))
    case("unsqueeze", [d], [x], lambda x: x.unsqueeze(d))
    to = [ri(1, 3)] + [ri(1, 4) if q == 1 else q for q in s]
    case("expand", [to], [x], lambda x: x.expand(to))
    times = [ri(1, 3) for _ in range(r + ri(0, 1))]
    case("repeat", [times], [x], lambda x: x.repeat(times))
    case("repeat_interleave", [3, d], [x], lambda x: x.repeat_interleave(3, d))
    n = s[d]
    p, q, st = ri(-n, n), ri(-n, n + 1), ri(1, 3)
    case("slice", [d, p, q, st], [x], lambda x: x[(slice(None),) * (d % r) + (slice(p, q, st),)])
    i = ri(-n, n - 1)
    case("select", [d, i], [x], lambda x: x.select(d, i))
    ln = ri(0, n + 1)
    case("narrow", [d, 0, ln], [x], lambda x: x.narrow(d, 0, ln))
    size = ri(1, 3)
    case("split", [size, d], [x], lambda x: x.split(size, d))
    case("chunk", [size, d], [x], lambda x: x.chunk(size, d))
    y = x_([ri(1, 4) if j == d % r else v for j, v in enumerate(s)])
    case("cat", [d], [x, y], lambda x, y: torch.cat([x, y], d))
    dd = ri(-r - 1, r)
    case("stack", [dd], [x, x_(s), x_(s)], lambda *t: torch.stack(t, dd))
    idx = torch.randint(0, n, (ri(1, 5),))
    case("index_select", [d, idx], [x], lambda x: x.index_select(d, idx))
    gs = [ri(1, 5) if j == d % r else ri(1, v) for j, v in enumerate(s)]
    gi = torch.randint(0, n, gs)
    case("gather", [d, gi, gs], [x], lambda x: x.gather(d, gi))
    src = x_(gs)
    case("scatter_add", [d, gi], [x, src], lambda x, src: x.scatter_add(d, gi, src))
    uniq = torch.stack([torch.randperm(n) for _ in range(max(1, x.numel() // n))], -1).reshape([n] + [v for j, v in enumerate(s) if j != d % r]).movedim(0, d)
    case("scatter", [d, uniq], [x, x_(s)], lambda x, y: x.scatter(d, uniq, y))
    ia = torch.randint(0, n, (3,))
    sa = x_([3 if j == d % r else v for j, v in enumerate(s)])
    case("index_add", [d, ia], [x, sa], lambda x, y: x.index_add(d, ia, y))
    fl = sorted({d % r, e % r})
    case("flip", [fl], [x], lambda x: x.flip(fl))
    sh = ri(-5, 5)
    case("roll", [sh, d], [x], lambda x: x.roll(sh, d))
    w = ri(1, n)
    case("unfold_dim", [d, w, st], [x], lambda x: x.unfold(d, w, st))
    if r >= 2:
        o = ri(-2, 3)
        if d % r != e % r: case("diagonal", [o, d, e], [x], lambda x: x.diagonal(o, d, e))
        case("tril", [o], [x], lambda x: x.tril(o))
        case("triu", [o], [x], lambda x: x.triu(o))
    v = x_([ri(1, 4)])
    o = ri(-2, 2)
    case("diag", [o], [v], lambda x: torch.diag(x, o))
    case("diag", [0], [x_([3, 4])], lambda x: torch.diag(x, 0))
    pd = [ri(-1, 3) for _ in range(2 * ri(1, r))]
    case("pad", [pd, "constant", 1.5], [x], lambda x: F.pad(x, pd, "constant", 1.5))
    im = x_([2, 2, ri(3, 5), ri(3, 5)])
    for mode in ("reflect", "replicate", "circular"):
        pd2 = [ri(0, 4) for _ in range(4)]
        case("pad", [pd2, mode, 0.0], [im], lambda x: F.pad(x, pd2, mode))
    case("pixel_shuffle", [2], [x_([2, 8, 2, 3])], lambda x: F.pixel_shuffle(x, 2))
    case("pixel_unshuffle", [2], [x_([1, 2, 4, 6])], lambda x: F.pixel_unshuffle(x, 2))
    case("channel_shuffle", [3], [x_([1, 6, 2, 2])], lambda x: F.channel_shuffle(x, 3))

# --- Summaries ---
for k in range(14):
    s = shape(ri(1, 4))
    x = x_(s)
    r = len(s)
    ties = (x * 1.5).round()
    d = ri(-r, r - 1)
    dims = sorted({ri(0, r - 1) for _ in range(ri(1, 2))})
    keep = bool(ri(0, 1))
    c = pick([0.0, 1.0])
    for name in ("sum", "mean", "amax", "amin", "logsumexp"):
        case(name, [dims, keep], [x], lambda x: getattr(torch, name)(x, dims, keepdim=keep))
        case(name, [list(range(r)), False], [x], lambda x: getattr(torch, name)(x, list(range(r))))
    case("amax", [dims, keep], [ties], lambda x: torch.amax(x, dims, keepdim=keep))
    case("amin", [dims, keep], [ties], lambda x: torch.amin(x, dims, keepdim=keep))
    n = math.prod(s[q] for q in dims)
    if n > c:
        case("var", [dims, c, keep], [x], lambda x: torch.var(x, dims, correction=c, keepdim=keep))
        if n > 1: case("std", [dims, c, keep], [x], lambda x: torch.std(x, dims, correction=c, keepdim=keep))
    case("prod", [[d], keep], [x], lambda x: torch.prod(x, d, keepdim=keep))
    case("prod", [[d], keep], [ties], lambda x: torch.prod(x, d, keepdim=keep))
    case("max", [d, keep], [x], lambda x: torch.max(x, d, keepdim=keep))
    case("min", [d, keep], [x], lambda x: torch.min(x, d, keepdim=keep))
    plain("argmax", [d], [x], lambda x: torch.argmax(x, d).ravel())
    plain("argmin", [d], [x], lambda x: torch.argmin(x, d).ravel())
    desc = bool(ri(0, 1))
    case("sort", [d, desc], [x], lambda x: torch.sort(x, d, desc))
    case("sort", [d, desc], [ties], lambda x: torch.sort(x, stable=True, dim=d, descending=desc))
    kk = ri(1, s[d])
    case("topk", [kk, d, desc], [x], lambda x: torch.topk(x, kk, d, desc))
    case("median", [d, keep], [x], lambda x: torch.median(x, d, keepdim=keep)[0])
    case("cumsum", [d], [x], lambda x: torch.cumsum(x, d))
    case("cumprod", [d], [x], lambda x: torch.cumprod(x, d))
    for p in (2.0, 1.0, INF, -INF, 3.0, 0.0):
        case("norm", [p, dims[:1], keep], [x], lambda x: torch.linalg.vector_norm(x, p, dims[:1], keepdim=keep))
    case("norm", [2.0, [0], False], [torch.zeros(3)], lambda x: torch.linalg.vector_norm(x, 2.0, 0))
    case("normalize", [2.0, d, 1e-12], [x], lambda x: F.normalize(x, 2.0, d))
    case("softmax", [d], [x * 3], lambda x: F.softmax(x, d))
    case("log_softmax", [d], [x * 3], lambda x: F.log_softmax(x, d))
    case("softmin", [d], [x * 3], lambda x: F.softmin(x, d))

# --- Comparisons, special functions, statistics ---
for k in range(8):
    a, b = broad()
    x, y = x_(a).round(), x_(b).round()
    for name in ("eq", "ne", "lt", "le", "gt", "ge"):
        plain("compare", [name], [x, y], lambda x, y: getattr(torch, name)(x, y).ravel())
    plain("compare", ["isclose"], [x_(a), x_(a)], lambda x, y: torch.isclose(x, y, 0.3, 0.2).ravel())
    p, q = x_(a), x_(b)
    q = torch.where(q.abs() < 0.2, torch.tensor(0.7), q)
    for name in ("fmax", "fmin", "fmod", "copysign", "logaddexp"):
        case(name, [], [p, q], getattr(torch, name))
    plain("floor_divide", [], [p, q], lambda x, y: torch.floor_divide(x, y).ravel())
    case("xlogy", [], [x, q.abs()], torch.xlogy, fixed=(0,))
    plain("heaviside", [], [x, q], lambda x, y: torch.heaviside(x, y).ravel())
    t = x_([3, 2])
    case("addcmul", [0.7], [t, x_([3, 2]), x_([2])], lambda x, a, b: torch.addcmul(x, a, b, value=0.7))
    case("addcdiv", [0.7], [t, x_([3, 2]), torch.rand(2) + 0.3], lambda x, a, b: torch.addcdiv(x, a, b, value=0.7))
    s = shape(ri(1, 3))
    x = x_(s, 3)
    case("deg2rad", [], [x], torch.deg2rad)
    case("rad2deg", [], [x], torch.rad2deg)
    case("lgamma", [], [x.abs() * 3 + 0.05 if k % 2 else x], torch.lgamma, 1e-8, 1e-3)
    case("digamma", [], [x.abs() * 3 + 0.05], torch.digamma, 1e-8, 1e-3)
    case("erfinv", [], [torch.rand(s) * 1.98 - 0.99], torch.erfinv, 1e-8, 1e-2)
    holes = torch.where(torch.rand(s) < 0.3, torch.tensor(math.nan), x_(s))
    odd = holes.clone()
    odd.ravel()[0] = INF
    plain("nan_to_num", [0.5, 9.0, -9.0], [odd], lambda x: torch.nan_to_num(x, 0.5, 9.0, -9.0).ravel())
    r = len(s)
    d = ri(-r, r - 1)
    plain("nansum", [[d]], [holes], lambda x: torch.nansum(x, d).ravel())
    plain("nanmean", [[d]], [torch.cat([holes, x_(s)], d)], lambda x: torch.nanmean(x, d).ravel())
    ties = (x_(s) * 1.5).round()
    plain("nonzero", [], [ties], lambda x: torch.nonzero(x).ravel())
    plain("unique", [], [ties], lambda x: flat(torch.unique(x, return_inverse=True, return_counts=True)))
    plain("histc", [5, -1.0, 2.0], [x], lambda x: torch.histc(x, 5, -1.0, 2.0))
    plain("histc", [4, 0.0, 0.0], [x], lambda x: torch.histc(x, 4))
    ks = ri(1, s[d])
    case("kthvalue", [ks, d], [x], lambda x: torch.kthvalue(x, ks, d)[0])
    qq = float(torch.rand(()))
    case("quantile", [qq, d, True], [x], lambda x: torch.quantile(x, qq, d, keepdim=True))
    for name in ("cummax", "cummin"):
        case(name, [d], [ties], lambda x: getattr(torch, name)(x, d))
    case("logcumsumexp", [d], [x], lambda x: torch.logcumsumexp(x, d))
    case("renorm", [2.0, d, 1.5], [x], lambda x: torch.renorm(x, 2.0, d, 1.5), 1e-6, 1e-3)
    case("diff", [1, d], [x], lambda x: torch.diff(x, 1, d))
    m = x_([ri(1, 3), ri(2, 5)])
    case("cov", [1.0], [m], lambda x: torch.cov(x.reshape(x.shape), correction=1).reshape(x.shape[0], x.shape[0]))
    if m.shape[0] > 1: case("corrcoef", [], [m], torch.corrcoef, 1e-8, 1e-3)
    # Shapes
    n = ri(1, 4)
    case("unbind", [d], [x], lambda x: torch.unbind(x, d))
    case("tensor_split", [n, d], [x], lambda x: torch.tensor_split(x, n, d))
    cut = ri(0, s[d])
    case("split_with_sizes", [[cut, s[d] - cut], d], [x], lambda x: torch.split(x, [cut, s[d] - cut], d))
    tm = [ri(1, 3) for _ in range(ri(1, 4))]
    case("tile", [tm], [x], lambda x: torch.tile(x, tm))
    sq = x_([ri(1, 3), ri(1, 4), 2])
    case("rot90", [k - 3], [sq], lambda x: torch.rot90(x, k - 3, (0, 1)))
    ti = torch.randint(0, x.numel(), (2, 3))
    case("take", [ti, [2, 3]], [x], lambda x: torch.take(x, ti))
    o = ri(-2, 2)
    case("diag_embed", [o], [x], lambda x: torch.diag_embed(x, o))
    n = s[d]
    idx = torch.randperm(n)[: ri(1, n)]
    src = x_([len(idx) if j == d % r else v for j, v in enumerate(s)])
    case("index_copy", [d, idx], [x, src], lambda x, y: x.index_copy(d, idx, y))
    case("index_fill", [d, idx, 2.5], [x], lambda x: x.index_fill(d, idx, 2.5))
    case("select_scatter", [d, int(idx[0])], [x, x_([v for j, v in enumerate(s) if j != d % r])], lambda x, y: torch.select_scatter(x, y, d, int(idx[0])))
    big = x_([6, 2])
    case("slice_scatter", [0, 1, 2], [big, x_([3, 2])], lambda x, y: torch.slice_scatter(x, y, 0, 1, 7, 2))
    gs = [ri(1, 5) if j == d % r else ri(1, v) for j, v in enumerate(s)]
    gi = torch.randint(0, n, gs)
    for how in ("sum", "mean", "amax", "amin", "prod"):
        for inc in (True, False):
            case("scatter_reduce", [d, gi, how, inc], [x, x_(gs)], lambda x, y: torch.scatter_reduce(x, d, gi, y, how, include_self=inc), 1e-8, 1e-3)
    # Products and linear algebra
    n, a, b, c = ri(1, 3), ri(1, 4), ri(1, 4), ri(1, 4)
    case("bmm", [], [x_([n, a, b]), x_([n, b, c])], torch.bmm)
    case("baddbmm", [0.5, 2.0], [x_([n, a, c]), x_([n, a, b]), x_([n, b, c])], lambda x, y, z: torch.baddbmm(x, y, z, beta=0.5, alpha=2.0))
    case("addbmm", [0.5, 2.0], [x_([a, c]), x_([n, a, b]), x_([n, b, c])], lambda x, y, z: torch.addbmm(x, y, z, beta=0.5, alpha=2.0))
    case("addmv", [0.5, 2.0], [x_([a]), x_([a, b]), x_([b])], lambda x, y, z: torch.addmv(x, y, z, beta=0.5, alpha=2.0))
    case("addr", [0.5, 2.0], [x_([a, b]), x_([a]), x_([b])], lambda x, y, z: torch.addr(x, y, z, beta=0.5, alpha=2.0))
    case("cross", [1], [x_([n, 3, a]), x_([n, 3, a])], lambda x, y: torch.cross(x, y, 1))
    case("kron", [], [x_([a, b]), x_([c, 2])], torch.kron)
    case("trace", [], [x_([a, b])], torch.trace)
    sq = x_([n, a, a]) + 2 * torch.eye(a)
    spd = sq @ sq.transpose(1, 2) + torch.eye(a)
    case("inverse", [], [sq], torch.inverse, 1e-7, 5e-2)
    case("det", [], [sq], torch.det, 1e-7, 1e-2)
    case("logdet", [], [spd], torch.logdet, 1e-7, 1e-2)
    plain("slogdet", [], [x_([n, a, a])], lambda x: flat(torch.linalg.slogdet(x)), 1e-7, 1e-2)
    case("solve", [], [sq, x_([n, a, c])], torch.linalg.solve, 1e-7, 5e-2)
    case("cholesky", [], [spd], torch.linalg.cholesky, 1e-7, 1e-2)
    case("cholesky_solve", [], [x_([n, a, c]), torch.linalg.cholesky(spd)], torch.cholesky_solve, 1e-7, 5e-2)
    tall = x_([a + 2, a]) + 2 * torch.eye(a + 2, a)
    case("pinverse", [], [tall], torch.pinverse, 1e-6, 5e-2)
    plain("lstsq", [], [tall, x_([a + 2, c])], lambda x, y: torch.linalg.lstsq(x, y).solution.ravel(), 1e-6, 1e-2)
    for pw in (0, 1, 3, 4, -2):
        case("matrix_power", [pw], [sq], lambda x: torch.matrix_power(x, pw), 1e-7, 5e-2)
    case("matrix_exp", [], [x_([n, a, a])], torch.matrix_exp, 1e-8, 1e-2)
    # Sampling an image
    im, gr = x_([n, 2, ri(2, 4), ri(2, 4)]), torch.rand(n, 3, 2, 2) * 3 - 1.5
    for ac in (False, True):
        th = x_([n, 2, 3])
        case("affine_grid", [[3, 4], ac], [th], lambda t: F.affine_grid(t, [n, 1, 3, 4], ac))
        for mode in ("nearest", "bilinear"):
            for out in ("zeros", "border", "reflection"):
                case("grid_sample", [mode, out, ac], [im, gr], lambda x, g: F.grid_sample(x, g, mode, out, ac), 1e-8, 5e-3)
case("inverse", [], [torch.tensor([[1.0, 2.0], [2.0, 4.0]])], torch.inverse)
case("cholesky", [], [torch.tensor([[1.0, 2.0], [2.0, 1.0]])], torch.linalg.cholesky)

MAXP = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}

# --- Ties, holes and borders that random numbers do not hit ---
nan = math.nan
u, v = torch.tensor([1.0, nan, 3.0, nan, 2.0]), torch.tensor([nan, 2.0, 1.0, nan, 5.0])
plain("holes", ["fmax"], [u, v], lambda x, y: torch.fmax(x, y))
plain("holes", ["fmin"], [u, v], lambda x, y: torch.fmin(x, y))
line = torch.tensor([1.0, 3.0, 3.0, nan, 9.0, nan, 2.0])
for name in ("cummax", "cummin"):
    plain("holes", [name], [line, line], lambda x, y: flat(getattr(torch, name)(x, 0)))
for n in (1, 2):
    for _ in range(4):
        x = torch.randint(0, 2, [2, 2] + [6] * n).double().to(torch.get_default_dtype())
        case("max_pool_indices", [[3], [1], [1], [1], False], [x], lambda x: MAXP[n](x, 3, 1, 1, return_indices=True))
sure, truth = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.5]), torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0])
plain("bce_edge", [], [sure, truth], lambda p, q: F.binary_cross_entropy(p, q, reduction="none"))
half = torch.tensor([-0.5, 0.0, 0.5, 1.0, -1.0, 0.25]).reshape(1, 1, 3, 2)
for out in ("zeros", "border", "reflection"):
    for ac in (False, True):
        plain("grid_edge", [out, ac], [torch.arange(16.0).reshape(1, 1, 4, 4) + 1, half], lambda x, g: F.grid_sample(x, g, "nearest", out, ac).ravel())

# --- Products and convolutions ---
for k in range(10):
    a, b, c = ri(1, 4), ri(1, 4), ri(1, 4)
    n, m = ri(1, 3), ri(1, 3)
    for s, t in [([a, b], [b, c]), ([b], [b]), ([b], [b, c]), ([a, b], [b]), ([n, a, b], [b, c]), ([n, a, b], [n, b, c]), ([a, b], [n, b, c]),
                 ([m, 1, a, b], [n, b, c]), ([m, n, a, b], [n, b, c]), ([b], [n, b, c]), ([n, a, b], [b]), ([a, b], [b + 1, c]), ([1, a, b], [n, b, c])]:
        case("matmul", [], [x_(s), x_(t)], torch.matmul)
    case("addmm", [0.5, 2.0], [x_([a, c]), x_([a, b]), x_([b, c])], lambda x, y, z: torch.addmm(x, y, z, beta=0.5, alpha=2.0))
    case("outer", [], [x_([a]), x_([b])], torch.outer)
    case("dot", [], [x_([a]), x_([a])], torch.dot)
    for rule, ss in [("ij,jk->ik", [[a, b], [b, c]]), ("bij,bjk->bik", [[n, a, b], [n, b, c]]), ("ij->ji", [[a, b]]), ("ii->i", [[a, a]]), ("ii", [[a, a]]), ("ij,ij->", [[a, b], [a, b]]),
                     ("i,j->ij", [[a], [b]]), ("bhqd,bhkd->bhqk", [[n, m, a, b], [n, m, c, b]]), ("ij,jk,kl->il", [[a, b], [b, c], [c, n]]), ("ij", [[a, b]]), ("ba,ac", [[b, a], [a, c]]), ("ijk->k", [[a, b, c]]), ("ij,kj->ijk", [[a, b], [c, b]])]:
        case("einsum", [rule], [x_(s) for s in ss], lambda *t: torch.einsum(rule, *t))
    case("bilinear", [], [x_([n, a]), x_([n, b]), x_([c, a, b]), x_([c])], F.bilinear)
    case("linear", [], [x_([m, n, a]), x_([b, a]), x_([b])], F.linear)
    case("cdist", [2.0], [x_([n, a, b]), x_([n, c, b])], lambda x, y: torch.cdist(x, y))
    case("pdist", [2.0], [x_([4, b])], lambda x: F.pdist(x))
    case("cosine_similarity", [1], [x_([a, b]), x_([a, b])], lambda x, y: F.cosine_similarity(x, y, 1))
    case("pairwise_distance", [2.0, True], [x_([a, b]), x_([a, b])], lambda x, y: F.pairwise_distance(x, y, 2.0, keepdim=True))
CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
BACK = {1: F.conv_transpose1d, 2: F.conv_transpose2d, 3: F.conv_transpose3d}
for k in range(60):
    n = [1, 2, 2, 3][k % 4]
    g = ri(1, 3)
    ci, co = g * ri(1, 2), g * ri(1, 2)
    ker = [ri(1, 3) for _ in range(n)]
    st, pa, di = [ri(1, 3) for _ in range(n)], [ri(0, 2) for _ in range(n)], [ri(1, 2) for _ in range(n)]
    img = [ri(3, 6 if n < 3 else 4) for _ in range(n)]
    if k % 9 == 0: ker, st, pa = [1] * n, [1] * n, [0] * n
    case("conv", [st, pa, di, g], [x_([ri(1, 2), ci] + img), x_([co, ci // g] + ker), x_([co])], lambda x, w, b: CONV[n](x, w, b, st, pa, di, g))
    op = [ri(0, max(s, d) - 1) for s, d in zip(st, di)]
    case("conv_transpose", [st, pa, di, g, op], [x_([ri(1, 2), ci] + [ri(1, 3) for _ in range(n)]), x_([ci, co // g] + ker), x_([co])], lambda x, w, b: BACK[n](x, w, b, st, pa, op, g, di))
AVGP = {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}
UNP = {1: F.max_unpool1d, 2: F.max_unpool2d, 3: F.max_unpool3d}
for k in range(36):
    n = [1, 2, 2, 3][k % 4]
    img = [ri(4, 7 if n < 3 else 5) for _ in range(n)]
    x = x_([ri(1, 2), ri(1, 2)] + img)
    ker = [ri(1, 3) for _ in range(n)]
    st, pa, di = [ri(1, 3) for _ in range(n)], [ri(0, q // 2) for q in ker], [ri(1, 2) for _ in range(n)]
    ceil, inc = bool(ri(0, 1)), bool(ri(0, 1))
    case("max_pool", [ker, st, pa, di, ceil], [x], lambda x: MAXP[n](x, ker, st, pa, di, ceil))
    case("max_pool_indices", [ker, st, pa, di, ceil], [x], lambda x: MAXP[n](x, ker, st, pa, di, ceil, return_indices=True))
    case("avg_pool", [ker, st, pa, ceil, inc], [x], lambda x: AVGP[n](x, ker, st, pa, ceil, inc))
    small, at = MAXP[n](x, 2, return_indices=True)
    case("max_unpool", [at, img], [small], lambda s: UNP[n](s, at, 2, output_size=img))
    o = [ri(1, 5) for _ in range(n)]
    case("adaptive_avg_pool", [o], [x], lambda x: {1: F.adaptive_avg_pool1d, 2: F.adaptive_avg_pool2d, 3: F.adaptive_avg_pool3d}[n](x, o))
    case("adaptive_max_pool", [o], [x], lambda x: {1: F.adaptive_max_pool1d, 2: F.adaptive_max_pool2d, 3: F.adaptive_max_pool3d}[n](x, o))
    if n == 2:
        case("lp_pool", [3.0, ker, st], [x.abs() + 0.1], lambda x: F.lp_pool2d(x, 3.0, ker, st))
        case("unfold", [ker, st, pa, di], [x], lambda x: F.unfold(x, ker, di, pa, st))
        u = F.unfold(x, ker, di, pa, st) if all(q + 2 * p >= d * (e - 1) + 1 for q, p, d, e in zip(img, pa, di, ker)) else None
        if u is not None: case("fold", [img, ker, st, pa, di], [u], lambda u: F.fold(u, img, ker, di, pa, st))
        for ac in (False, True):
            case("interpolate", [o, "cubic", ac], [x], lambda x: F.interpolate(x, o, mode="bicubic", align_corners=ac))
    for mode in ("nearest", "nearest-exact", "area"):
        case("interpolate", [o, mode, False], [x], lambda x: F.interpolate(x, o, mode=mode))
    for ac in (False, True):
        case("interpolate", [o, "linear", ac], [x], lambda x: F.interpolate(x, o, mode={1: "linear", 2: "bilinear", 3: "trilinear"}[n], align_corners=ac))

# --- Norms, embeddings, attention ---
for k in range(10):
    c = 2 * ri(1, 3)
    s = [ri(2, 3), c] + [ri(1, 3) for _ in range(ri(0, 2))]
    x, w, b = x_(s, 2) + 1, x_([c]), x_([c])
    rm, rv = x_([c]), torch.rand(c) + 0.5

    def bn(x, w, b, train):
        m, v = rm.clone(), rv.clone()
        return F.batch_norm(x, m, v, w, b, train, 0.3, 1e-4), m, v
    case("batch_norm", [True, 0.3, 1e-4], [x, w, b, rm, rv], lambda x, w, b, m, v: bn(x, w, b, True), 1e-8, 1e-3)
    case("batch_norm", [False, 0.3, 1e-4], [x, w, b, rm, rv], lambda x, w, b, m, v: bn(x, w, b, False), 1e-8, 1e-3)
    if len(s) > 2 and math.prod(s[2:]) > 1: case("instance_norm", [], [x, w, b], lambda x, w, b: F.instance_norm(x, weight=w, bias=b), 1e-8, 2e-3)
    dims = ri(1, len(s) - 1)
    ns = s[len(s) - dims:]
    if math.prod(ns) > 1:
        case("layer_norm", [dims], [x, x_(ns), x_(ns)], lambda x, w, b: F.layer_norm(x, ns, w, b), 1e-8, 2e-3)
    case("rms_norm", [dims, 1e-6], [x, x_(ns)], lambda x, w: F.rms_norm(x, ns, w, 1e-6), 1e-8, 1e-3)
    gx = x_([ri(1, 2), c, 3, 2], 2)
    case("group_norm", [2], [gx, w, b], lambda x, w, b: F.group_norm(x, 2, w, b), 1e-8, 2e-3)
    size = ri(1, 4)
    case("local_response_norm", [size, 0.1, 0.75, 1.5], [gx], lambda x: F.local_response_norm(x, size, 0.1, 0.75, 1.5))
    e = x_([5, 3])
    idx = torch.randint(0, 5, (2, ri(1, 4)))
    case("embedding", [idx, list(idx.shape), None], [e], lambda e: F.embedding(idx, e))
    case("embedding", [idx, list(idx.shape), 2], [e], lambda e: F.embedding(idx, e, 2))
    flat_i = torch.randint(0, 5, (7,))
    off = torch.tensor([0, 2, 2, 5])
    for mode in ("sum", "mean", "max"):
        case("embedding_bag", [flat_i, off, mode], [e], lambda e: F.embedding_bag(flat_i, e, off, mode=mode))
    q, kk, v = x_([2, 3, 4]), x_([2, 5, 4]), x_([2, 5, 2])
    case("attention", [], [q, kk, v], F.scaled_dot_product_attention)
    case("attention", [], [q, kk, v, x_([3, 5])], lambda q, k, v, m: F.scaled_dot_product_attention(q, k, v, m))
    case("causal_attention", [], [x_([2, 4, 3])], lambda q: F.scaled_dot_product_attention(q, q, q, is_causal=True))

# --- Losses ---
for k in range(12):
    n, c = ri(1, 4), ri(2, 5)
    for red in ("none", "mean", "sum"):
        x, y = x_([n, c]), x_([n, c])
        p, q = torch.rand(n, c) * 0.98 + 0.01, torch.rand(n, c)
        w = torch.rand(n, c) + 0.1
        cw = torch.rand(c) + 0.1
        sg = torch.where(torch.rand(n, c) < 0.5, 1.0, -1.0)
        t = torch.randint(0, c, (n,))
        a = float(torch.rand(()) + 0.2)
        case("l1_loss", [red], [x, y], lambda x, y: F.l1_loss(x, y, reduction=red))
        case("mse_loss", [red], [x, y], lambda x, y: F.mse_loss(x, y, reduction=red))
        case("huber_loss", [a, red], [x, y], lambda x, y: F.huber_loss(x, y, red, a))
        case("smooth_l1_loss", [a, red], [x, y], lambda x, y: F.smooth_l1_loss(x, y, reduction=red, beta=a))
        case("bce", [red], [p, q], lambda p, q: F.binary_cross_entropy(p, q, reduction=red))
        case("bce", [red], [p, q, w], lambda p, q, w: F.binary_cross_entropy(p, q, w, reduction=red), fixed=(2,))
        case("bce_logits", [red], [x, q], lambda x, q: F.binary_cross_entropy_with_logits(x, q, reduction=red))
        case("bce_logits_pos", [red], [x, q, cw], lambda x, q, cw: F.binary_cross_entropy_with_logits(x, q, pos_weight=cw, reduction=red), fixed=(2,))
        case("nll_loss", [t, None, None, red], [x], lambda x: F.nll_loss(x, t, reduction=red))
        ig = int(t[0]) if n > 1 and len(set(t.tolist())) > 1 else None
        for ls in (0.0, 0.2):
            case("cross_entropy", [t, ig, ls, red], [x], lambda x: F.cross_entropy(x, t, ignore_index=-100 if ig is None else ig, label_smoothing=ls, reduction=red))
            case("cross_entropy_weight", [t, ig, ls, red], [x, cw], lambda x, cw: F.cross_entropy(x, t, cw, ignore_index=-100 if ig is None else ig, label_smoothing=ls, reduction=red), fixed=(1,))
            soft = torch.softmax(y, 1)
            case("cross_entropy_soft", [ls, red], [x, soft], lambda x, s: F.cross_entropy(x, s, label_smoothing=ls, reduction=red))
        im = x_([n, c, 2, 2])
        ti = torch.randint(0, c, (n, 2, 2))
        case("cross_entropy", [ti, None, 0.1, red], [im], lambda x: F.cross_entropy(x, ti, label_smoothing=0.1, reduction=red))
        lx = F.log_softmax(x, 1)
        q2 = torch.softmax(y, 1)
        case("kl_div", [False, red], [lx, torch.where(q2 < 0.15, 0.0, q2)], lambda a, b: F.kl_div(a, b, reduction=red), fixed=(1,))
        case("kl_div", [True, red], [lx, torch.log(q2)], lambda a, b: F.kl_div(a, b, reduction=red, log_target=True))
        case("hinge_embedding", [a, red], [x, sg], lambda x, s: F.hinge_embedding_loss(x, s, a, reduction=red), fixed=(1,))
        case("margin_ranking", [a, red], [x, y, sg], lambda x, y, s: F.margin_ranking_loss(x, y, s, a, reduction=red))
        s1 = sg[:, 0]
        case("cosine_embedding", [a / 2, red], [x, y, s1], lambda x, y, s: F.cosine_embedding_loss(x, y, s, a / 2, reduction=red))
        case("soft_margin", [red], [x, sg], lambda x, s: F.soft_margin_loss(x, s, reduction=red), fixed=(1,))
        for pp in (1, 2):
            case("multi_margin", [t, pp, a, red], [x], lambda x: F.multi_margin_loss(x, t, pp, a, reduction=red))
        ml = torch.full((n, c), -1)
        for r in range(n):
            z = torch.randperm(c)[: ri(0, c)]
            ml[r, : len(z)] = z
        case("multilabel_margin", [ml, red], [x], lambda x: F.multilabel_margin_loss(x, ml, reduction=red))
        case("multilabel_soft_margin", [red], [x, (sg + 1) / 2], lambda x, s: F.multilabel_soft_margin_loss(x, s, reduction=red))
        for sw in (False, True):
            case("triplet_margin", [a, sw, red], [x, y, x_([n, c])], lambda x, y, z: F.triplet_margin_loss(x, y, z, a, swap=sw, reduction=red))
        cnt = torch.randint(0, 5, (n, c)).double()
        case("poisson_nll", [True, True, red], [x, cnt], lambda x, t: F.poisson_nll_loss(x, t, True, True, reduction=red), fixed=(1,))
        case("poisson_nll", [False, False, red], [p, cnt], lambda x, t: F.poisson_nll_loss(x, t, False, False, reduction=red), fixed=(1,))
        case("gaussian_nll", [True, red], [x, y, w], lambda x, y, w: F.gaussian_nll_loss(x, y, w, full=True, reduction=red))
        T, N = ri(4, 7), ri(1, 3)
        tl = [ri(1, 3) for _ in range(N)]
        il = [ri(3, T) for _ in range(N)]
        tg = torch.randint(1, c, (sum(tl),))
        zi = bool(ri(0, 1))
        case("ctc_loss", [tg, il, tl, 0, zi, red], [x_([T, N, c])], lambda x: F.ctc_loss(F.log_softmax(x, -1), tg, torch.tensor(il), torch.tensor(tl), zero_infinity=zi, reduction=red), 1e-8, 1e-3)

# --- Recurrent layers and transformers: tensors are the inputs, then the parameters in order ---
def model(op, params, m, inputs, f, order=None, tol=1e-8, loose=2e-3):
    names = order or [n for n, _ in m.named_parameters()]
    for q in m.parameters(): q.data = torch.randn(q.shape) * 0.5
    ps = dict(m.named_parameters())

    def run(*ts):
        k = len(inputs)
        return f(lambda *a, **kw: torch.func.functional_call(m, dict(zip(names, ts[k:])), a, kw), *ts[:k])
    case(op, params, list(inputs) + [ps[n].detach() for n in names], run, tol, loose)


for k in range(5):
    for kind in ("tanh", "relu", "lstm", "gru"):
        i, h, ly, bi, bf = ri(1, 3), ri(1, 3), ri(1, 2), bool(ri(0, 1)), bool(ri(0, 1))
        bias = k != 3
        t, n = ri(1, 4), ri(1, 2)
        kw = dict(num_layers=ly, bidirectional=bi, batch_first=bf, bias=bias)
        m = nn.LSTM(i, h, **kw) if kind == "lstm" else nn.GRU(i, h, **kw) if kind == "gru" else nn.RNN(i, h, nonlinearity=kind, **kw)
        x = x_([n, t, i] if bf else [t, n, i])
        st = [x_([ly * (2 if bi else 1), n, h]) for _ in range(2 if kind == "lstm" else 1)]
        head = [kind, i, h, ly, bi, bf, bias]
        model("recurrent", head + [False], m, [x], lambda m, x: (lambda o: (o[0], *(o[1] if kind == "lstm" else [o[1]])))(m(x)))
        model("recurrent", head + [True], m, [x] + st, lambda m, x, *s: (lambda o: (o[0], *(o[1] if kind == "lstm" else [o[1]])))(m(x, tuple(s) if kind == "lstm" else s[0])))
for k in range(8):
    heads = ri(1, 2)
    d = heads * ri(1, 3)
    bf = bool(ri(0, 1))
    n, t, s = ri(1, 2), ri(1, 3), ri(2, 4)
    q, v = x_([n, t, d]), x_([n, s, d])
    if not bf: q, v = q.transpose(0, 1), v.transpose(0, 1)
    padm = torch.zeros(n, s, dtype=torch.bool)
    padm[0, -1] = k % 2 == 0
    m = nn.MultiheadAttention(d, heads, batch_first=bf)
    model("multihead", [d, heads, bf, padm], m, [q, v], lambda m, q, v: m(q, v, v, key_padding_mask=padm))
    model("multihead_mask", [d, heads, bf], m, [q, v, x_([t, s])], lambda m, q, v, a: m(q, v, v, attn_mask=a))
    nf, act = bool(k & 1), pick(["relu", "gelu"])
    enc = nn.TransformerEncoderLayer(d, heads, 5, 0.0, act, 1e-5, bf, nf)
    model("encoder_layer", [d, heads, act, bf, nf], enc, [q], lambda m, q: m(q))
    dec = nn.TransformerDecoderLayer(d, heads, 5, 0.0, act, 1e-5, bf, nf)
    cm = torch.triu(torch.full((t, t), -INF), 1)
    model("decoder_layer", [d, heads, act, bf, nf], dec, [q, v], lambda m, q, v: m(q, v, tgt_mask=cm))
    if k < 3:
        tr = nn.Transformer(d, heads, 2, 2, 5, 0.0, act, batch_first=bf, norm_first=nf)
        model("transformer", [d, heads, act, bf, nf], tr, [v, q], lambda m, v, q: m(v, q))

# --- Optimizers: the first tensor is the start, the rest are gradients; expected is every step ---
def optimize(name, extra, make, tol=1e-8, loose=1e-3, dims=None):
    for k in range(3):
        s = dims or [ri(1, 3), ri(1, 4)]
        x = x_(s)
        gs = [x_(s) for _ in range(6)]

        def run(x, *gs):
            p = nn.Parameter(x)
            o = make([p])
            seen = []
            for g in gs:
                p.grad = g.clone()
                o.step()
                seen += flat([p])
            return seen
        plain("optim", [name] + extra, [x] + gs, run, tol, loose)


O = torch.optim
for wd in (0.0, 0.1):
    for mo, da, ne in ((0.0, 0.0, False), (0.9, 0.0, False), (0.9, 0.3, False), (0.8, 0.0, True)):
        optimize("sgd", [0.1, wd, mo, da, ne], lambda p: O.SGD(p, 0.1, mo, da, wd, ne))
    for am in (False, True):
        optimize("adam", [0.05, wd, 0.8, 0.95, 1e-6, am], lambda p: O.Adam(p, 0.05, (0.8, 0.95), 1e-6, wd, am))
        optimize("adamw", [0.05, wd, 0.8, 0.95, 1e-6, am], lambda p: O.AdamW(p, 0.05, (0.8, 0.95), 1e-6, wd, am))
    optimize("adamax", [0.05, wd, 0.8, 0.95, 1e-6], lambda p: O.Adamax(p, 0.05, (0.8, 0.95), 1e-6, wd))
    optimize("nadam", [0.05, wd, 0.8, 0.95, 1e-6, 0.01], lambda p: O.NAdam(p, 0.05, (0.8, 0.95), 1e-6, wd, 0.01))
    optimize("radam", [0.05, wd, 0.8, 0.95, 1e-6], lambda p: O.RAdam(p, 0.05, (0.8, 0.95), 1e-6, wd))
    optimize("radam", [0.05, wd, 0.8, 0.5, 1e-6], lambda p: O.RAdam(p, 0.05, (0.8, 0.5), 1e-6, wd))
    optimize("adagrad", [0.1, wd, 0.1, 0.2, 1e-8], lambda p: O.Adagrad(p, 0.1, 0.1, wd, 0.2, 1e-8))
    optimize("adadelta", [0.9, wd, 0.8, 1e-5], lambda p: O.Adadelta(p, 0.9, 0.8, 1e-5, wd))
    for mo, ce in ((0.0, False), (0.9, False), (0.0, True), (0.7, True)):
        optimize("rmsprop", [0.01, wd, 0.9, 1e-6, mo, ce], lambda p: O.RMSprop(p, 0.01, 0.9, 1e-6, wd, mo, ce), 1e-7, 2e-2)
    optimize("asgd", [0.1, wd, 0.01, 0.75, 2.0], lambda p: O.ASGD(p, 0.1, 0.01, 0.75, 2.0, wd))
    for dims in (None, [5], [2, 3, 2]):
        optimize("adafactor", [0.1, wd, 1e-3, 1.0, -0.8], lambda p: O.Adafactor(p, 0.1, eps=(torch.finfo(torch.float32).eps, 1e-3), weight_decay=wd), 1e-6, 1e-3, dims)
# PyTorch rounds to 16 bits inside Muon; record what it computes without that.
import inspect
from torch.optim import _muon
exec(inspect.getsource(_muon._zeropower_via_newtonschulz).replace("dtype=torch.bfloat16", "dtype=torch.float64"), _muon.__dict__)
for wd, ne in ((0.0, True), (0.1, True), (0.1, False)):
    for dims in ([3, 4], [5, 2], [3, 3]):
        optimize("muon", [0.1, wd, 0.9, ne, 1e-7, 5], lambda p: O.Muon(p, 0.1, wd, 0.9, ne), 1e-8, 1e-3, dims)
optimize("rprop", [0.05, 0.0, 0.5, 1.2, 1e-3, 0.08], lambda p: O.Rprop(p, 0.05, (0.5, 1.2), (1e-3, 0.08)))
optimize("defaults_adam", [], lambda p: O.Adam(p))
optimize("defaults_adamw", [], lambda p: O.AdamW(p))
optimize("defaults_rmsprop", [], lambda p: O.RMSprop(p))
optimize("defaults_adagrad", [], lambda p: O.Adagrad(p))
optimize("defaults_adadelta", [], lambda p: O.Adadelta(p))
optimize("defaults_adamax", [], lambda p: O.Adamax(p))
optimize("defaults_nadam", [], lambda p: O.NAdam(p))
for wolfe in (None, "strong_wolfe"):
    for start in ([-1.2, 1.0], [0.0, 0.0], [2.0, -1.0], [0.5, 2.5]):
        for hist in (2, 10):
            def rosen(x):
                p = nn.Parameter(x)
                o = O.LBFGS([p], lr=1.0 if wolfe else 0.05, max_iter=6, history_size=hist, line_search_fn=wolfe)
                seen = []
                for _ in range(5):
                    def closure():
                        o.zero_grad()
                        l = (1 - p[0]) ** 2 + 5 * (p[1] - p[0] ** 2) ** 2
                        l.backward()
                        return l
                    seen += [float(o.step(closure))] + flat([p])
                return seen
            plain("lbfgs", [1.0 if wolfe else 0.05, 6, hist, wolfe is not None], [torch.tensor(start)], rosen, 1e-5, 5e-2)

# --- Schedules: the learning rate at every step ---
S = O.lr_scheduler


def schedule(name, extra, make, n=30, lr=0.4):
    def run():
        o = O.SGD([nn.Parameter(torch.zeros(1))], lr, 0.9)
        s = make(o)
        seen = []
        for _ in range(n):
            seen.append(o.param_groups[0]["lr"])
            o.step()
            s.step()
        return seen
    plain("schedule", [name, n, lr] + extra, [], run, 1e-9, 1e-9)


schedule("step", [7, 0.5], lambda o: S.StepLR(o, 7, 0.5))
schedule("multistep", [[3, 9, 20], 0.3], lambda o: S.MultiStepLR(o, [3, 9, 20], 0.3))
schedule("constant", [0.25, 6], lambda o: S.ConstantLR(o, 0.25, 6))
schedule("linear", [0.2, 0.9, 11], lambda o: S.LinearLR(o, 0.2, 0.9, 11))
schedule("exponential", [0.93], lambda o: S.ExponentialLR(o, 0.93))
schedule("polynomial", [12, 2.0], lambda o: S.PolynomialLR(o, 12, 2.0))
schedule("cosine", [9, 0.01], lambda o: S.CosineAnnealingLR(o, 9, 0.01))
schedule("restarts", [4, 2, 0.02], lambda o: S.CosineAnnealingWarmRestarts(o, 4, 2, 0.02))
schedule("restarts", [5, 1, 0.0], lambda o: S.CosineAnnealingWarmRestarts(o, 5, 1, 0.0))
for lin in (False, True):
    for three in (False, True):
        schedule("onecycle", [0.9, 30, 0.3, lin, 20.0, 100.0, three], lambda o: S.OneCycleLR(o, 0.9, 30, pct_start=0.3, anneal_strategy="linear" if lin else "cos", div_factor=20.0, final_div_factor=100.0, three_phase=three), 29)
for i, mode in enumerate(("triangular", "triangular2", "exp_range")):
    schedule("cyclic", [0.1, 0.8, 4, 6, i, 0.97], lambda o: S.CyclicLR(o, 0.1, 0.8, 4, 6, mode, 0.97))
schedule("sequence", [], lambda o: S.SequentialLR(o, [S.ConstantLR(o, 0.1, 100), S.ExponentialLR(o, 0.9)], [5]))
schedule("chained", [], lambda o: S.ChainedScheduler([S.ConstantLR(o, 0.1, 4), S.ExponentialLR(o, 0.9)]))
for mx, ab, cd in ((False, False, 0), (True, False, 2), (False, True, 1), (True, True, 0)):
    ms = [round(float(v), 3) for v in torch.randn(40).abs() + 0.5]

    def plateau():
        o = O.SGD([nn.Parameter(torch.zeros(1))], 1.0)
        s = S.ReduceLROnPlateau(o, "max" if mx else "min", 0.5, 2, 0.05, "abs" if ab else "rel", cd, 0.01)
        seen = []
        for m in ms:
            s.step(m)
            seen.append(o.param_groups[0]["lr"])
        return seen
    plain("plateau", [mx, ab, cd], [torch.tensor(ms)], lambda t: plateau())

# --- Gradients of a whole model ---
for k in range(6):
    s = [ri(1, 4), ri(1, 3)]
    x = x_(s, 3)
    for mn, nt in ((1.0, 2.0), (0.5, 1.0), (2.0, INF), (1.5, 3.0)):
        def clip(x):
            p = nn.Parameter(x)
            (p ** 2).sum().backward()
            n = nn.utils.clip_grad_norm_([p], mn, nt)
            return [float(n)] + flat([p.grad])
        plain("clip_norm", [mn, nt], [x], clip)

    def clipv(x):
        p = nn.Parameter(x)
        (p ** 2).sum().backward()
        nn.utils.clip_grad_value_([p], 0.7)
        return flat([p.grad])
    plain("clip_value", [0.7], [x], clipv)

if __name__ == "__main__":
    # --- Additional ops checked with gradients ---
    for s in ([2, 3], [3, 4]):
        a = x_(s, 2)
        b = x_([s[0] + 1, s[1]], 2)
        case("fliplr", [], [a], lambda x: torch.fliplr(x))
        case("flipud", [], [a], lambda x: torch.flipud(x))
        case("diagflat", [0], [a], lambda x: torch.diagflat(x, 0))
        case("diagflat", [1], [a], lambda x: torch.diagflat(x, 1))
        case("inner", [], [a, b], lambda x, y: torch.inner(x, y))
        case("true_divide", [], [a, a.abs() + 0.5], lambda x, y: torch.true_divide(x, y))
    u = x_([5], 2)
    v = x_([5], 2)
    case("vdot", [], [u, v], lambda x, y: torch.vdot(x, y))
    case("inner", [], [u, v], lambda x, y: torch.inner(x, y))
    # --- Batch C ops checked with gradients ---
    for s in ([2, 3], [3, 2]):
        a = x_(s, 2)
        b = x_(s, 2)
        case("logaddexp2", [], [a, b], lambda x, y: torch.logaddexp2(x, y))
        case("float_power", [], [a.abs() + 0.5, b.clamp(-1.5, 1.5)], lambda x, y: torch.float_power(x, y))
        case("ldexp", [], [a, b.clamp(-2.0, 2.0)], lambda x, y: torch.ldexp(x, y))
        case("scaled_addmm", [0.5, 1.5], [a, a, b.t()], lambda x, y, z: torch.addmm(x, y, z, beta=0.5, alpha=1.5))
        plain("i0", [], [a.clamp(-4.0, 4.0)], lambda x: flat([torch.special.i0(x)]), 1e-6)
    big = x_([2, 3, 4], 2)
    case("sum_to_size", ["3,1"], [big], lambda x: x.sum_to_size(3, 1))
    spd = x_([3, 3], 1)
    spd = spd @ spd.t() + 2.0 * torch.eye(3, dtype=torch.float64)
    L = torch.linalg.cholesky(spd)
    plain("cholesky_inverse", [], [L], lambda x: flat([torch.cholesky_inverse(x)]))
    # --- Batch D ops checked against PyTorch 2.16.0 ---
    pa = x_([2, 3], 3).abs() + 0.5
    pb = x_([2, 3], 3).abs() + 0.2
    case("positive", [], [pa], lambda x: torch.positive(x))
    case("dist", [2.0], [pa, pb], lambda x, y: torch.dist(x, y, 2.0))
    plain("igamma", [], [pa, pb], lambda x, y: flat([torch.special.gammainc(x, y)]), 1e-6)
    plain("igammac", [], [pa, pb], lambda x, y: flat([torch.special.gammaincc(x, y)]), 1e-6)
    plain("polygamma", [1], [pa], lambda x: flat([torch.special.polygamma(1, x)]), 1e-5)
    print("\n".join(OUT))
