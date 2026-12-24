"""Records what pandas answers, for `conform` to replay. Usage: pandas_reference.py > pandas_cases.txt

One case per line, tab-separated: operation, parameters (|), table, second table, expected
table or `!` for an error, relative tolerance. A table is columns joined by `;`, each
`name:type:cell,cell` with type f, i, s, b or t (microseconds) and `~` for a missing cell.
"""
import datetime as dt
import io
import re
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261224)
nan, inf = np.nan, np.inf
OUT = []


def esc(s):
    if s == "":
        return "%-"
    return "".join(c if c.isalnum() and c.isascii() or c in " _.+'" or ord(c) > 127 else "%%%02X" % ord(c) for c in s)


def cells(s):
    s = pd.Series(s).reset_index(drop=True)
    k = s.dtype.kind
    if isinstance(s.dtype, pd.CategoricalDtype):
        return cells(s.astype(s.cat.categories.dtype))
    if k == "M":
        return "t", ["~" if v is pd.NaT else str(int(pd.Timestamp(v).as_unit("us").asm8.view("i8"))) for v in s]
    if k == "b":
        return "b", ["1" if v else "0" for v in s]
    if k in "iu":
        return "i", [str(int(v)) for v in s]
    if k == "f":
        return "f", ["~" if v != v else repr(float(v)) for v in s]
    have = [v for v in s if not pd.isna(v)]
    if have and all(isinstance(v, (bool, int, float, np.bool_, np.integer, np.floating)) for v in have):
        return "f", ["~" if pd.isna(v) else repr(float(v)) for v in s]
    return "s", ["~" if pd.isna(v) else esc(str(v)) for v in s]


def table(d):
    if isinstance(d, pd.Series):
        d = pd.DataFrame({"r": d.reset_index(drop=True)})
    if isinstance(d, (list, np.ndarray)):
        d = pd.DataFrame({"r": d})
    if not isinstance(d, pd.DataFrame):
        d = pd.DataFrame({"r": [d]})
    parts = []
    for i, n in enumerate(d.columns):
        t, v = cells(d.iloc[:, i])
        parts.append(f"{esc(str(n))}:{t}:{','.join(v)}")
    return ";".join(parts)


# Answers of pandas that are not followed, each explained in CORRECTNESS.md.
def skipped(op, params, d):
    x = d.iloc[:, 0] if len(d.columns) else pd.Series([])
    wild = x.dtype == float and np.isinf(x).any()
    if op in ("sum", "mean", "cumsum") and x.dtype == float and x.abs().max() >= 1e16: return True
    if op == "quantile" and (wild or x.dtype == "int64" and len(x) and abs(float(x.min())) > 2.0**62): return True
    if op in ("rolling", "expanding") and params[0] == "sem" and wild: return True
    if op == "to_datetime" and params[0].endswith("j") and x[0] == "2021-366": return True
    if op == "read_csv" and params[0].startswith("a%2Cb%0A1%2C2%2C3"): return True
    return False


def case(op, params, d, f, d2=None, rtol=1e-9):
    if skipped(op, params, d):
        return
    try:
        want = table(f(d.copy()) if d2 is None else f(d.copy(), d2.copy()))
    except (ValueError, TypeError, KeyError, IndexError, AssertionError, ZeroDivisionError, pd.errors.MergeError, OverflowError, re.error):
        want = "!"
    if op == "agg" and params[2] in ("skew", "kurt") and want.endswith("r:i:"):
        return  # No groups at all: pandas forgets that these are floats.
    p = "|".join("~" if x is None else ("1" if x is True else "0" if x is False else str(x)) for x in params)
    OUT.append("\t".join([op, p, table(d), "" if d2 is None else table(d2), want, repr(float(rtol))]))


def F(*v): return pd.Series(list(v), dtype="float64")
def I(*v): return pd.Series(list(v), dtype="int64")
def B(*v): return pd.Series(list(v), dtype="bool")
def S(*v): return pd.Series(list(v), dtype="str")
def T(*v): return pd.Series(pd.to_datetime(list(v), format="ISO8601")).astype("datetime64[us]") if v else pd.Series([], dtype="datetime64[us]")


def rf(n, gaps=0.2, ties=True):
    v = rng.integers(-4, 5, n) / 2 if ties else rng.normal(size=n) * 10.0 ** rng.integers(-3, 4)
    return pd.Series(np.where(rng.random(n) < gaps, nan, v), dtype="float64")
def ri(n, lo=-3, hi=4): return pd.Series(rng.integers(lo, hi, n), dtype="int64")
def rb(n): return pd.Series(rng.random(n) < 0.5, dtype="bool")
WORDS = ["a", "b", "ab", "", "B", "é", "z z", None]
def rs(n, words=WORDS): return S(*[words[i] for i in rng.integers(0, len(words), n)])
def rt(n, gaps=0.15, days=2000):
    base = np.datetime64("2023-12-28", "us").astype("int64")
    v = base + rng.integers(0, days * 86400, n) * 1_000_000 + rng.integers(0, 3, n) * 250_000
    s = pd.Series(v.astype("datetime64[us]"))
    s[rng.random(n) < gaps] = pd.NaT
    return s


floats = [F(), F(nan), F(3.5), F(nan, nan), F(1, 2, 3, 4), F(5, 5, 5, 5, 5), F(-0.0, 0.0), F(1, nan, 3, nan, nan, 9),
          F(inf, 1, 2), F(inf, -inf, 1), F(1e16, 1, -1e16), F(1e8, 1e8 + 1, 1e8 + 2, 1e8 + 3), F(0.1, 0.1, 0.1),
          F(nan, 1, 2, nan), F(3, 1, 2, 3, 1)]
floats += [rf(int(n)) for n in rng.integers(1, 14, 25)] + [rf(int(n), 0.1, False) for n in rng.integers(4, 40, 20)]
ints = [I(), I(7), I(1, 2, 3), I(2**53 + 1, 2**53 + 3, -5), I(3, 3, 1), I(-(2**63), 2**63 - 1, 0)] + [ri(int(n)) for n in rng.integers(1, 14, 12)]
bools = [B(), B(True), B(True, False, True), B(False, False)] + [rb(int(n)) for n in rng.integers(2, 9, 5)]
strs = [S(), S(None), S(""), S("a", "b", "a"), S("b", None, "a", "", None)] + [rs(int(n)) for n in rng.integers(1, 12, 15)]
times = [T(), T(None), T("2024-02-29"), T("2024-01-01", None, "2023-01-01")] + [rt(int(n)) for n in rng.integers(1, 12, 15)]
numeric = floats + ints + bools
every = numeric + strs + times
X = lambda s: pd.DataFrame({"x": s})

# --- Statistics ---
for s in numeric:
    d = X(s)
    for op in ["sum", "mean", "min", "max", "median", "prod"]:
        case(op, [], d, lambda d: float(getattr(d.x, op)()), rtol=1e-12 if op != "prod" else 1e-9)
    if s.dtype != "bool":
        for op in ["var", "std", "sem"]:
            for ddof in [0, 1, 2]:
                case(op, [ddof], d, lambda d: float(getattr(d.x, op)(ddof=ddof)))
        for q in [0, 0.1, 0.25, 0.5, 0.9, 1]:
            case("quantile", [q], d, lambda d: float(d.x.quantile(q)), rtol=1e-12)
        if len(s) == 0 or np.abs(s).max() < 1e15:
            case("skew", [], d, lambda d: float(d.x.skew()), rtol=1e-7)
            case("kurt", [], d, lambda d: float(d.x.kurt()), rtol=1e-7)
            for lag in [1, 2]:
                if np.isfinite(s.dropna()).all():
                    case("autocorr", [lag], d, lambda d: float(d.x.autocorr(lag)), rtol=1e-7)
for q in [-0.1, 1.1, nan]:
    case("quantile", [q], X(F(1, 2)), lambda d: float(d.x.quantile(q)) if q == q else 1 / 0)
for s in every:
    d = X(s)
    case("count", [], d, lambda d: int(d.x.count()), rtol=0)
    case("nunique", [], d, lambda d: int(d.x.nunique()), rtol=0)
    case("unique", [], d, lambda d: d.x.drop_duplicates(), rtol=0)
    case("is_unique", [], d, lambda d: bool(d.x.is_unique), rtol=0)
    if s.dtype.kind != "O" and not isinstance(s.dtype, pd.StringDtype):
        case("is_mono_inc", [], d, lambda d: bool(d.x.is_monotonic_increasing), rtol=0)
        case("is_mono_dec", [], d, lambda d: bool(d.x.is_monotonic_decreasing), rtol=0)
        there = d.x.dropna()
        case("idxmin", [], d, lambda d: int(np.argmin(d.x[d.x.notna()])) if False else (-1 if there.empty else int(there.idxmin())), rtol=0)
        case("idxmax", [], d, lambda d: -1 if there.empty else int(there.idxmax()), rtol=0)
    case("mode", [], d, lambda d: d.x.mode(), rtol=0)
    for norm, asc, drop in [(0, 0, 1), (1, 0, 1), (0, 1, 1), (0, 0, 0)]:
        case("value_counts", [norm, asc, drop], d, lambda d: d.x.value_counts(normalize=bool(norm), ascending=bool(asc), dropna=bool(drop)).rename_axis("x").reset_index())
for _ in range(40):
    n = int(rng.integers(0, 15))
    d = pd.DataFrame({"x": rf(n), "y": rf(n, 0.1, bool(rng.integers(0, 2)))})
    case("cov", [1], d, lambda d: float(d.x.cov(d.y)))
    for m in ["pearson", "spearman", "kendall"]:
        case("corr", [m], d, lambda d: float(d.x.corr(d.y, method=m)))
    d["z"] = ri(n)
    d["s"] = rs(n)
    for m in ["pearson", "spearman", "kendall"]:
        case("frame_corr", [m], d, lambda d: d.corr(method=m, numeric_only=True).reset_index(names="column"))
    case("frame_cov", [], d, lambda d: d.cov(numeric_only=True).reset_index(names="column"))
    if n:
        case("describe", [], d, lambda d: d.describe(include=[np.number]).reset_index(names="statistic"))

# --- Series operations ---
for s in every:
    d = X(s)
    text = isinstance(s.dtype, pd.StringDtype)
    case("isna", [], d, lambda d: d.x.isna(), rtol=0)
    case("notna", [], d, lambda d: d.x.notna(), rtol=0)
    case("dropna", [], d, lambda d: d.x.dropna(), rtol=0)
    for lim in [None, 1, 2]:
        case("ffill", [lim], d, lambda d: d.x.ffill(limit=lim), rtol=0)
        case("bfill", [lim], d, lambda d: d.x.bfill(limit=lim), rtol=0)
    if s.dtype != "bool":
        for p in [0, 1, -1, 3, 50, -50]:
            case("shift", [p], d, lambda d: d.x.shift(p), rtol=0)
    if not text:
        for m in ["average", "min", "max", "first", "dense"]:
            for asc, pct in [(1, 0), (0, 0), (1, 1)]:
                case("rank", [m, asc, pct], d, lambda d: d.x.rank(method=m, ascending=bool(asc), pct=bool(pct)), rtol=1e-14)
    for so in [0, 1]:
        def fac(d):
            c, u = pd.factorize(d.x, sort=bool(so))
            return pd.Series(c, dtype="int64")
        case("factorize", [so], d, fac, rtol=0)
    for asc, first in [(1, 0), (0, 0), (1, 1), (0, 1)]:
        case("sort_by", [asc, first], d, lambda d: d.assign(row=np.arange(len(d))).sort_values("x", ascending=bool(asc), na_position="first" if first else "last", kind="stable"), rtol=0)
for s in numeric:
    d = X(s)
    if s.dtype != "bool":
        for op in ["cumsum", "cumprod", "cummin", "cummax"]:
            case(op, [], d, lambda d: getattr(d.x, op)(), rtol=1e-11)
        for p in [1, -1, 2]:
            case("diff", [p], d, lambda d: d.x.astype(float).diff(p), rtol=0)
            case("pct_change", [p], d, lambda d: d.x.astype(float).pct_change(p), rtol=1e-9)
        case("fillna", [9.5], d, lambda d: d.x.fillna(9.5) if d.x.dtype == float else d.x, rtol=0)
        case("interpolate", [], d, lambda d: d.x.interpolate())
        case("clip", [-1, 1.5], d, lambda d: d.x.clip(-1, 1.5).astype(float), rtol=0)
        case("abs", [], d, lambda d: d.x.abs(), rtol=0)
        for k in [0, 1, 2]:
            case("round", [k], d, lambda d: d.x.round(k), rtol=1e-15)
        for inc in ["both", "left", "right", "neither"]:
            case("between", [-1, 2, inc], d, lambda d: d.x.between(-1, 2, inclusive=inc), rtol=0)
        for right, low in [(1, 0), (0, 0), (1, 1)]:
            case("cut", ["-2 0 1.5 4", right, low], d, lambda d: pd.Series(pd.cut(d.x, [-2, 0, 1.5, 4], labels=False, right=bool(right), include_lowest=bool(low))).fillna(-1).astype("int64"), rtol=0)
        if np.isfinite(s.dropna()).all() and s.count() and s.abs().max() < 1e15:
            for q in [1, 2, 4]:
                case("qcut", [q], d, lambda d: pd.Series(pd.qcut(d.x, q, labels=False)).fillna(-1).astype("int64"), rtol=0)
    for t in ["f", "i", "b", "s"]:
        if t == "s" and s.dtype == float: continue
        if t == "b" and s.isna().any(): continue
        case("astype", [t], d, lambda d: d.x.astype({"f": float, "i": "int64", "b": bool, "s": "str"}[t]), rtol=0)
case("cut", ["1 1 2", 1, 0], X(F(1)), lambda d: pd.cut(d.x, [1, 1, 2], labels=False))
case("cut", ["2 1", 1, 0], X(F(1)), lambda d: pd.cut(d.x, [2, 1], labels=False))
for v in [S("1", " 2.5 ", None, "-3e2", "inf"), S("1", "x"), S("4", "5")]:
    case("astype", ["f"], X(v), lambda d: d.x.astype(float), rtol=0)
    case("to_numeric", [], X(v), lambda d: pd.to_numeric(d.x, errors="coerce").astype(float), rtol=0)
for kind in [rf, ri, rs, rt]:
    for _ in range(12):
        n, m = int(rng.integers(0, 10)), int(rng.integers(0, 5))
        a, b, c = X(kind(n)), X(kind(m)), kind(n)
        case("isin", [], a, lambda d, e: d.x.isin(e.x), b, rtol=0)
        case("combine_first", [], a, lambda d, e: d.x.combine_first(e.x), X(c), rtol=0)
        mask = rb(n)
        case("where", [], a, lambda d, e: d.x.where(e.x), X(mask), rtol=0)
        d = pd.DataFrame({"x": a.x, "y": c})
        for op in ["eq", "ne", "lt", "le", "gt", "ge"]:
            case(op, [], d, lambda d: getattr(d.x, op)(d.y), rtol=0)
for _ in range(25):
    n = int(rng.integers(1, 12))
    for a, b in [(rf(n), rf(n)), (ri(n), ri(n)), (ri(n, -20, 20), ri(n, 1, 6)), (ri(n), rf(n)), (rf(n, 0.1, False), rf(n, 0.1, False)), (ri(n, -20, 20), ri(n, -6, 0))]:
        for op in ["add", "sub", "mul", "div", "floordiv", "mod", "pow"]:
            if op == "pow" and a.dtype == b.dtype == "int64": continue
            # The methods of pandas 3.1 give 0 for x // 0 and x % 0; its operators give inf and nan.
            sign = {"floordiv": lambda d: d.x // d.y, "mod": lambda d: d.x % d.y}.get(op)
            case(op, [], pd.DataFrame({"x": a, "y": b}), sign or (lambda d: getattr(d.x, op)(d.y)), rtol=1e-12)
for _ in range(10):
    d = X(ri(8))
    case("replace", [], d, lambda d, e: d.x.replace(dict(zip(e.a, e.b))), pd.DataFrame({"a": I(1, 2, 9), "b": I(10, 1, 5)}), rtol=0)

# --- Text ---
texts = strs + [S("  pad ", "\tx\n", "Hello World", "éCOLE maße", "x-y-z", "--", None, "ÀB c1d e_f", "12", "-7", "+3", "日本 語", "o'neil it's", "aaa", "ab ab")]
for s in texts:
    d = X(s)
    st = lambda d: d.x.str
    for op in ["lower", "upper", "strip", "lstrip", "rstrip", "capitalize", "title", "len"]:
        case("str_" + op, [], d, lambda d: getattr(st(d), op)(), rtol=0)
    for p in ["a", "ab", "-", "é", " "]:
        case("str_contains", [esc(p)], d, lambda d: st(d).contains(p, regex=False, na=False).astype(bool), rtol=0)
        case("str_startswith", [esc(p)], d, lambda d: st(d).startswith(p, na=False).astype(bool), rtol=0)
        case("str_endswith", [esc(p)], d, lambda d: st(d).endswith(p, na=False).astype(bool), rtol=0)
        case("str_count", [esc(p)], d, lambda d: st(d).count(p), rtol=0)
        case("str_find", [esc(p)], d, lambda d: st(d).find(p), rtol=0)
        case("str_replace", [esc(p), "xy"], d, lambda d: st(d).replace(p, "xy", regex=False), rtol=0)
        for i in [0, 1, -1, 5]:
            case("str_split_get", [esc(p), i], d, lambda d: S(*[None if not isinstance(v, list) or not -len(v) <= i < len(v) else v[i] for v in st(d).split(p, regex=False)]), rtol=0)
    for a, b, k in [(0, 2, 1), (1, None, 1), (-2, None, 1), (None, None, -1), (None, None, 2), (5, 1, -2), (-9, 9, 3), (3, 1, 1), (None, 1, -1)]:
        case("str_slice", [a, b, k], d, lambda d: st(d).slice(a, b, k), rtol=0)
    for i in [0, 2, -1, -4, 99]:
        case("str_get", [i], d, lambda d: st(d).get(i).astype("str"), rtol=0)
    for w in [0, 1, 4, 5, 9]:
        for side in ["left", "right", "both"]:
            case("str_pad", [w, side, "%2A"], d, lambda d: st(d).pad(w, side, "*"), rtol=0)
        case("str_zfill", [w], d, lambda d: st(d).zfill(w), rtol=0)
    for k in [0, 1, 3]:
        case("str_repeat", [k], d, lambda d: st(d).repeat(k), rtol=0)
    case("str_cat", [esc("-")], pd.DataFrame({"x": s, "y": s[::-1].reset_index(drop=True)}), lambda d: d.x.str.cat(d.y, sep="-"), rtol=0)

# --- More text, and regular expressions ---
odd = S("Straße ǅ", "١٢", "²½", "½", "Ⅷ", "\x1c \t", "ΑΣ ς", "Hello World", "Hello world", "HELLO", "a1", "1a", "A", "ªb", "日本", "\u00a0", "They're Here", "x|y", "y|z|x", "İ", "", None)
wide = lambda d: d.astype("str")
for s in texts + [odd]:
    d = X(s)
    for op in ["lower", "swapcase", "casefold"]:
        if op == "swapcase" and s is odd: continue  # Letters whose other case is not one letter.
        case("str_" + op, [], d, lambda d: getattr(st(d), op)(), rtol=0)
    for op in ["isalpha", "isalnum", "isdecimal", "isdigit", "isnumeric", "isspace", "isascii", "islower", "isupper", "istitle"]:
        case("str_" + op, [], d, lambda d: getattr(st(d), op)().fillna(False).astype(bool), rtol=0)
    for cut in ["a", " x", "-+", "é", "ab\n\t"]:
        for op in ["strip", "lstrip", "rstrip"]:
            case("str_" + op + "_of", [esc(cut)], d, lambda d: getattr(st(d), op)(cut), rtol=0)
    for p in ["a", "ab", "-", "é", " ", "", "aa"]:
        case("str_rfind", [esc(p)], d, lambda d: st(d).rfind(p), rtol=0)
        for op in ["removeprefix", "removesuffix"]:
            case("str_" + op, [esc(p)], d, lambda d: getattr(st(d), op)(p), rtol=0)
        for op in ["index", "rindex"]:
            case("str_" + op, [esc(p)], X(s[s.str.contains(p, regex=False, na=True)]), lambda d: getattr(st(d), op)(p), rtol=0)
            case("str_" + op, [esc(p)], d, lambda d: getattr(st(d), op)(p), rtol=0)
        if p and len(s) and s.notna().any():
            for op in ["partition", "rpartition"]:
                case("str_" + op, [esc(p)], d, lambda d: wide(getattr(st(d), op)(p)), rtol=0)
            for n in [-1, 1, 2]:
                for op in ["split", "rsplit"]:
                    case("str_" + op, [esc(p), n], d, lambda d: wide(getattr(st(d), op)(p, n=n, expand=True)), rtol=0)
        if p and p != "":
            for n in [0, 1, 2]:
                case("str_replace_n", [esc(p), "xy", n], d, lambda d: st(d).replace(p, "xy", n=n, regex=False), rtol=0)
            case("str_replace_n", [esc(p.upper()), "xy", -1, "fold"], d, lambda d: st(d).replace(p.upper(), "xy", case=False, regex=False), rtol=0)
    if s.notna().any() and s.fillna("").str.strip().ne("").any():
        for n in [-1, 1, 2]:
            for op in ["split", "rsplit"]:
                case("str_" + op, ["%-", n], d, lambda d: wide(getattr(st(d), op)(n=n, expand=True)), rtol=0)
    for a, b in [(0, 1), (1, None), (None, 2), (-2, None), (3, 1), (-9, 99), (None, None), (50, 60)]:
        case("str_slice_replace", [a, b, "%2A%2A"], d, lambda d: st(d).slice_replace(a, b, "**"), rtol=0)
for v in [S("a|b", "b|c", None, "", "a"), S("x"), S("z|z|y", "é|a b")]:
    case("str_get_dummies", [esc("|")], X(v), lambda d: d.x.str.get_dummies("|").astype("int64"), rtol=0)
    case("str_get_dummies", [esc(" ")], X(v), lambda d: d.x.str.get_dummies(" ").astype("int64"), rtol=0)

def regex_cases(p, s):
    try:
        g = re.compile(p).groups
    except (re.error, OverflowError):
        g = 0
    d = X(s)
    for fold in [0, 1]:
        k = dict(case=not fold)
        case("re_contains", [esc(p), fold], d, lambda d: st(d).contains(p, na=False, **k).astype(bool), rtol=0)
        case("re_match", [esc(p), fold], d, lambda d: st(d).match(p, na=False, **k).astype(bool), rtol=0)
        case("re_fullmatch", [esc(p), fold], d, lambda d: st(d).fullmatch(p, na=False, **k).astype(bool), rtol=0)
        if g < 2:
            case("re_findall", [esc(p), fold], d, lambda d: st(d).findall(p, flags=re.I if fold else 0).map(lambda v: "\x1f".join(v), na_action="ignore").fillna("").astype("str"), rtol=0)
        if g:
            case("re_extract", [esc(p), fold], d, lambda d: wide(st(d).extract(p, flags=re.I if fold else 0)), rtol=0)
            if len(s) and st(d).contains(p, na=False, **k).any():
                case("re_extractall", [esc(p), fold], d, lambda d: st(d).extractall(p, flags=re.I if fold else 0).astype("str").reset_index(names=["row", "match"]), rtol=0)
    case("re_count", [esc(p)], d, lambda d: st(d).count(p), rtol=0)
    for to, n in [("<>", -1), ("[\\1]" if g else "\\n", -1), ("[\\g<0>]", 1)]:
        case("re_replace", [esc(p), esc(to), n], d, lambda d: st(d).replace(p, to, n=n, regex=True), rtol=0)
    if p and s.notna().any():
        case("re_split", [esc(p), 2], d, lambda d: wide(st(d).split(p, n=2, regex=True, expand=True)), rtol=0)

samples = S("foo-12 bar_7", "", "aaa", "abab", "2024-01-31, 2023-12-01", "a.b@c.org x@y.io", "line1\nline2\n", "é É ß", "((x))", None, "Tab\tend", "  two  gaps ", "١٢3", "aXbxc")
for p in [r"\d+", r"[a-c]+", r"(\d+)-(\d+)", r"(?P<user>[\w.]+)@(?P<host>[\w.]+)", r"^\w+", r"\w+$", r"$", r"^", r"\b", r"\B", r"\bx", r"a*", r"a*?", r"a+?", r"(a|ab)(c|bcd)?", r"(a)|(b)", r"(a)|b", r"x*",
          r"[^a-z\s]", r"[]a]", r"[^]a]", r"[a\-z]", r"[a-]", r"[\d-]", r"a{2}", r"a{1,2}", r"a{,2}", r"a{2,}", r"a{", r"a{x}", r"{", r"a{2,1}", r"(", r")", r"[", r"*", r"a**", r"+a", r"a|*",
          r"(?:ab)+", r"(ab)+", r"(a*)*", r"(a*)+", r"(a|b)*", r"(?:a?)*b", r"(?:a|b*)*", r"((a)|(b))+", r".", r".+", r"\s+", r"\S+", r"\W", r"\D+", r"line\d$", r"(?m)^line\d$", r"(?s).+", r"(?i)FOO", r"(?im)^LINE", r"\A\w", r"\w\Z",
          r"\.", r"\q", r"\x61", r"\u00e9", r"[z-a]", r"(?P<a>x)(?P<a>y)", r"(?P<1a>x)", r"", r"()", r"(|a)+", r"(a|)+", r"é", r"\(", "a\\", r"[\w@.]+", r"\t", r"^*", r"(?:^)*a", r"x{0}", r"(?:x{0,3}){2}", r"\$?", r"|a", r"a||b", r"[[]", r"(a+)(a*)"]:
    regex_cases(p, samples)
def rand_regex(depth):
    r = int(rng.integers(0, 12))
    if depth == 0 or r < 4:
        return ["a", "b", "c", ".", "[ab]", "[^a]", r"\w", r"\b", "^", "$", " ", r"\d"][int(rng.integers(0, 12))]
    if r < 7: return rand_regex(depth - 1) + rand_regex(depth - 1)
    if r < 9: return "(" + rand_regex(depth - 1) + "|" + rand_regex(depth - 1) + ")"
    if r < 10: return "(" + rand_regex(depth - 1) + ")"
    return "(?:" + rand_regex(depth - 1) + ")" + ["*", "+", "?", "*?", "+?", "??", "{2}", "{1,3}", "{0,2}?"][int(rng.integers(0, 9))]
for _ in range(600):
    p = rand_regex(4)
    v = S(*["".join("abc 1A"[i] for i in rng.integers(0, 6, int(rng.integers(0, 9)))) for _ in range(6)])
    regex_cases(p, v)


# --- Times ---
edge = T("2024-02-29 23:59:59.999999", "1969-12-31 23:59:59", "1900-03-01", "2000-02-29 12:00", "2024-12-30", "2021-01-03", "2020-12-31", "2023-01-01", "2024-03-31 07:30:15.5", "1600-01-01", "2262-01-01", None)
for s in times + [edge, edge.dropna()] + [rt(12, 0.1, 30000) for _ in range(6)]:
    d = X(s)
    for op in ["year", "month", "day", "hour", "minute", "second", "microsecond", "dayofweek", "dayofyear", "quarter", "days_in_month"]:
        case("dt_" + op, [], d, lambda d: getattr(d.x.dt, op).astype(float if d.x.isna().any() else "int64"), rtol=0)
    case("dt_week", [], d, lambda d: d.x.dt.isocalendar().week.astype(float if d.x.isna().any() else "int64"), rtol=0)
    for op in ["is_leap_year", "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end", "is_year_start", "is_year_end"]:
        case("dt_" + op, [], d, lambda d: getattr(d.x.dt, op), rtol=0)
    case("dt_normalize", [], d, lambda d: d.x.dt.normalize(), rtol=0)
    for step, name in [(3600, "h"), (900, "15min"), (86400, "D"), (7, "7s")]:
        for op in ["floor", "ceil", "round"]:
            case("dt_" + op, [step], d, lambda d: getattr(d.x.dt, op)(name), rtol=0)
    for m in [1, -1, 12, -25, 3]:
        case("dt_add_months", [m], d, lambda d: d.x + pd.DateOffset(months=m), rtol=0)
    case("dt_month_name", [], d, lambda d: d.x.dt.month_name().astype("str"), rtol=0)
    case("dt_day_name", [], d, lambda d: d.x.dt.day_name().astype("str"), rtol=0)
    fmt = "%Y/%m/%d %I:%M:%S.%f %p %a %A %b %B %j %y %H %%"
    case("dt_strftime", [esc(fmt)], d, lambda d: d.x.dt.strftime(fmt).astype("str"), rtol=0)
    case("astype", ["s"], d, lambda d: d.x.astype("str"), rtol=0)
    case("dt_seconds_since", [], pd.DataFrame({"x": s, "y": s[::-1].reset_index(drop=True)}), lambda d: (d.x - d.y).dt.total_seconds(), rtol=1e-15)
for v, f in [(["2024-01-31", "2024-02-29", None], None), (["2023-02-29"], None), (["2024-13-01"], None), (["2024-01-01 10:20"], None), (["2024-01-01T10:20:30"], None),
             (["2024-01-01 10:20:30.25"], None), (["2024-01-01 24:00:00"], None), (["hello"], None), (["2024-01-01x"], None),
             (["31/12/2023", "01/02/2024"], "%d/%m/%Y"), (["12/31/23", "01/02/69", "01/02/68"], "%m/%d/%y"), (["5 March 2020", "17 may 2021"], "%d %B %Y"), (["05-Mar-2020"], "%d-%b-%Y"),
             (["12:30 AM 2020-01-01", "12:30 PM 2020-01-01", "01:05 pm 2020-01-01"], "%I:%M %p %Y-%m-%d"), (["2020-366", "2020-001"], "%Y-%j"), (["2021-366"], "%Y-%j"), (["2020-01-01 5"], "%Y-%m-%d"), (["10%"], "%d%%")]:
    for co in [0, 1]:
        case("to_datetime", [esc(f or ""), co], X(S(*v)), lambda d: pd.to_datetime(d.x, format=f or "ISO8601", errors="coerce" if co else "raise"), rtol=0)
for start in ["2024-01-31 05:00", "2023-12-30", "2024-01-01"]:
    for freq, name in [("day", "D"), ("6h", "6h"), ("B", "B"), ("W", "W"), ("MS", "MS"), ("ME", "ME"), ("QS", "QS"), ("QE", "QE"), ("YS", "YS"), ("YE", "YE")]:
        for n in [0, 1, 7]:
            case("date_range", [freq, n], X(T(start)), lambda d: pd.Series(pd.date_range(d.x[0], periods=n, freq=name)), rtol=0)

# --- Windows ---
AGGS = ["sum", "mean", "min", "max", "std", "var", "sem", "median", "count", "skew", "kurt", "first", "last", "nunique", "q0.3"]
def win(w, a): return w.quantile(float(a[1:])) if a[0] == "q" else getattr(w, a)()
series = [F(), F(1, 2, 3, 4, 5, 6), F(nan, 1, nan, nan, 4, 5), F(1e8, 1, 2, 3, 4), F(inf, 1, 2, 3), I(3, 1, 2)]
series += [rf(int(n)) for n in rng.integers(5, 25, 8)] + [rf(int(n), 0.1, False) for n in rng.integers(8, 40, 6)]
for s in series:
    d = X(s)
    for a in AGGS:
        tol = 1e-6 if a in ("skew", "kurt") else 1e-8
        for w, mp, ce in [(1, None, 0), (2, None, 0), (3, 1, 0), (3, None, 1), (4, 2, 1), (5, 0, 0), (100, 1, 0)]:
            if a in ("skew", "kurt") and s.max() > 1e6: continue
            case("rolling", [a, w, mp, ce], d, lambda d: win(d.x.rolling(w, min_periods=mp, center=bool(ce)), a), rtol=tol)
        for mp in [1, 3]:
            case("expanding", [a, mp], d, lambda d: win(d.x.expanding(mp), a), rtol=tol)
    if np.isfinite(s.dropna()).all():
        for kind, v in [("alpha", 0.3), ("com", 2), ("span", 5), ("halflife", 1.5), ("alpha", 1)]:
            for adj, ig, mp in [(1, 0, 0), (0, 0, 0), (1, 1, 2), (0, 1, 0)]:
                e = lambda d: d.x.ewm(**{kind: v}, adjust=bool(adj), ignore_na=bool(ig), min_periods=mp)
                case("ewm_mean", [kind, v, adj, ig, mp], d, lambda d: e(d).mean())
                for bias in [0, 1]:
                    case("ewm_var", [kind, v, adj, ig, mp, bias], d, lambda d: e(d).var(bias=bool(bias)), rtol=1e-7)
                case("ewm_std", [kind, v, adj, ig, mp, 0], d, lambda d: e(d).std(), rtol=1e-7)
case("rolling", ["sum", 2, 3, 0], X(F(1, 2)), lambda d: d.x.rolling(2, min_periods=3).sum())
for a in [0, 1.5, -1]:
    case("ewm_mean", ["alpha", a, 1, 0, 0], X(F(1, 2)), lambda d: d.x.ewm(alpha=a).mean())

# --- Group-by ---
GA = ["sum", "mean", "min", "max", "count", "std", "var", "sem", "median", "prod", "first", "last", "nunique", "size", "skew", "kurt", "any", "all", "q0.25"]
def agg(g, a): return g.quantile(float(a[1:])) if a[0] == "q" else getattr(g, a)()
def small(n):
    return pd.DataFrame({"k": [ri(n, 0, 3), rs(n), rf(n), rb(n), rt(n, 0.3, 1)][rng.integers(0, 5)], "j": [ri(n, 0, 2), rs(n, ["u", "v", None])][rng.integers(0, 2)],
                         "f": rf(n), "g": rf(n, 0.1, False), "i": ri(n), "b": rb(n), "s": rs(n), "t": rt(n)})
for step in range(60):
    n = int(rng.integers(0 if step == 0 else 1, 16))
    d = small(n)
    for keys in [["k"], ["k", "j"]]:
        for v in ["f", "g", "i", "b", "s", "t"]:
            for a in GA:
                if v in "st" and a not in ("min", "max", "count", "first", "last", "nunique", "size"): continue
                if v == "b" and a not in ("sum", "mean", "count", "first", "last", "any", "all", "size", "nunique"): continue
                if step % 3 and a in ("sem", "prod", "any", "all", "skew", "kurt"): continue
                sort, drop = int(rng.integers(0, 2)), int(rng.integers(0, 4) > 0)
                def go(d):
                    r = agg(d.groupby(keys, sort=bool(sort), dropna=bool(drop))[v], a)
                    return r.reset_index(name="r")
                case("agg", [" ".join(keys), v, a, sort, drop], d[keys + [v]], go, rtol=1e-6 if a in ("skew", "kurt") else 1e-9)
    g = d.groupby("k")
    for a in ["sum", "mean", "max", "count", "std"]:
        case("transform", ["k", "f", a], d[["k", "f"]], lambda d: d.groupby("k").f.transform(a))
    for op in ["cumsum", "shift", "rank", "diff", "ffill"]:
        case("group_map", ["k", "f", op], d[["k", "f"]], lambda d: getattr(d.groupby("k").f, op)())
    case("cumcount", ["k"], d[["k"]].dropna().reset_index(drop=True), lambda d: d.groupby("k").cumcount(), rtol=0)
    case("ngroup", ["k"], d[["k"]].dropna().reset_index(drop=True), lambda d: d.groupby("k").ngroup(), rtol=0)
    case("group_head", ["k", 2], d.dropna(subset=["k"]).reset_index(drop=True)[["k", "i"]], lambda d: d.groupby("k").head(2), rtol=0)
    # --- Tables ---
    case("dropna", ["f s", 0], d, lambda d: d.dropna(subset=["f", "s"]), rtol=0) if False else None
    case("frame_dropna", ["f s", 0], d, lambda d: d.dropna(subset=["f", "s"]), rtol=0)
    case("frame_dropna", ["f s", 1], d, lambda d: d.dropna(subset=["f", "s"], how="all"), rtol=0)
    case("frame_dropna", ["", 0], d, lambda d: d.dropna(), rtol=0)
    case("dropna_thresh", [7], d, lambda d: d.dropna(thresh=7), rtol=0)
    for keep in ["first", "last", False]:
        for sub in ["k", "k j", ""]:
            e = d[["k", "j", "i"]]
            case("duplicated", [sub, keep or "none"], e, lambda d: d.duplicated(sub.split() or None, keep=keep), rtol=0)
            case("drop_duplicates", [sub, keep or "none"], e, lambda d: d.drop_duplicates(sub.split() or None, keep=keep), rtol=0)
    for by, asc, first in [("k i", "1 0", 0), ("j f s", "0 1 0", 0), ("s k", "1 1", 1), ("f i", "", 0)]:
        case("sort_values", [by, asc, first], d.assign(row=np.arange(n)), lambda d: d.sort_values(by.split(), ascending=[x == "1" for x in asc.split()] or True, na_position="first" if first else "last", kind="stable"), rtol=0)
    for k in [0, 2, 50]:
        case("head", [k], d, lambda d: d.head(k), rtol=0)
        case("tail", [k], d, lambda d: d.tail(k), rtol=0)
        e = d.dropna(subset=["f"]).reset_index(drop=True)
        case("nlargest", [k, "f"], e, lambda d: d.nlargest(k, "f"), rtol=0)
        case("nsmallest", [k, "f"], e, lambda d: d.nsmallest(k, "f"), rtol=0)
    case("isna_sum", [], d, lambda d: d.isna().sum().rename_axis("column").reset_index(name="missing"), rtol=0)
    case("melt", ["k", "", "variable", "value"], d[["k", "f", "i"]], lambda d: d.melt("k"), rtol=0)
    case("melt", ["k j", "i", "v", "w"], d[["k", "j", "i", "f"]], lambda d: d.melt(["k", "j"], ["i"], "v", "w"), rtol=0)
    e = pd.DataFrame({"k": rs(n, ["p", "q", None]), "c": rs(n, ["m", "n", "o"]), "f": d.f, "i": d.i})
    for a in ["mean", "sum", "count", "max", "size"]:
        for v in ["f", "i"]:
            if a == "size": continue
            case("pivot_table", ["k", "c", v, a], e, lambda d: d.pivot_table(index="k", columns="c", values=v, aggfunc=a).reset_index())
    case("pivot", ["k", "c", "i"], e.dropna(subset=["k"]).reset_index(drop=True)[:4], lambda d: d.pivot(index="k", columns="c", values="i").reset_index())
    case("crosstab", ["k", "c"], e, lambda d: pd.crosstab(d.k, d.c).reset_index(), rtol=0)
    for df1 in [0, 1]:
        case("get_dummies", ["k", df1], e, lambda d: pd.get_dummies(d, columns=["k"], drop_first=bool(df1)), rtol=0)
        case("get_dummies", ["k c", df1], e, lambda d: pd.get_dummies(d, columns=["k", "c"], drop_first=bool(df1)), rtol=0)
        case("get_dummies", ["i", df1], e, lambda d: pd.get_dummies(d, columns=["i"], drop_first=bool(df1)), rtol=0)
    r = pd.DataFrame({"t": rt(n, 0.1, 3).sort_values().reset_index(drop=True), "f": d.f, "i": d.i})
    for step_s, name in [(3600 * 12, "12h"), (86400, "D"), (5400, "90min")]:
        for v, a in [("f", "mean"), ("f", "sum"), ("i", "sum"), ("f", "count"), ("f", "max")]:
            if r.t.notna().any():
                case("resample", ["t", step_s, v, a], r, lambda d: d.dropna(subset=["t"]).resample(name, on="t")[v].agg(a).reset_index(name=f"{v}_{a}"))

# --- Merging ---
for step in range(80):
    n, m = int(rng.integers(0, 9)), int(rng.integers(0, 9))
    kind = [lambda n: ri(n, 0, 4), lambda n: rs(n), lambda n: rf(n), lambda n: rt(n, 0.2, 1).dt.floor("6h")][step % 4]
    a = pd.DataFrame({"k": kind(n), "j": ri(n, 0, 2), "v": ri(n), "l": rs(n)})
    b = pd.DataFrame({"k": kind(m), "j": ri(m, 0, 2), "v": rf(m), "r": ri(m), "t": rt(m)})
    for how in ["inner", "left", "right", "outer"]:
        case("merge", ["k", how], a, lambda d, e: d.merge(e, on="k", how=how), b, rtol=0)
        case("merge", ["k j", how], a, lambda d, e: d.merge(e, on=["k", "j"], how=how), b, rtol=0)
        case("merge_on", ["v", "r", how], a, lambda d, e: d.merge(e, left_on="v", right_on="r", how=how), b, rtol=0)
    case("merge", ["", "cross"], a, lambda d, e: d.merge(e, how="cross"), b, rtol=0)
    case("concat", [0], a, lambda d, e: pd.concat([d, e], ignore_index=True), b.drop(columns="t"), rtol=0) if n and m else None
    case("concat", [1], a, lambda d, e: pd.concat([d, e], ignore_index=True, join="inner"), b, rtol=0) if n and m else None
    x = pd.DataFrame({"k": np.sort(rng.integers(0, 12, n)).astype("int64"), "a": ri(n)})
    y = pd.DataFrame({"k": np.sort(rng.integers(0, 12, m)).astype("int64"), "b": ri(m)})
    for way in ["backward", "forward", "nearest"]:
        case("merge_asof", ["k", way], x, lambda d, e: pd.merge_asof(d, e, on="k", direction=way), y, rtol=0)
case("merge", ["zz", "inner"], X(I(1)), lambda d, e: d.merge(e, on="zz"), X(I(1)))
case("merge_asof", ["x", "backward"], X(I(2, 1)), lambda d, e: pd.merge_asof(d, e, on="x"), X(I(1)))

# --- CSV ---
docs = ["a,b,c\n1,1.5,x\n2,,y\n", "a,b\n1,True\n2,False\n", "a,b\nTRUE,NA\nfalse,x\n", "a\n\n1\n\n2\n", "a,a,a\n1,2,3\n", "a,b\n1\n2,3\n", "a,b\n1,2,3\n",
        "x,y\n\"p,q\",\"say \"\"hi\"\"\"\n\"two\nlines\",z\n", "a,b\nnan,null\nNULL,None\n", "a\ninf\n-inf\n", "a,b\n 1 , x \n2,y\n", "a,b\n1e3,-0\n+5,007\n", ",b\n1,2\n",
        "a,b\n,\n", "a\n1\nx\n3.5\n", "a,b,c\n9223372036854775807,-9223372036854775808,1\n", "a\nTrue\n\nx\n", "a,b\r\n1,2\r\n", "d,v\n2024-01-01,1\n2024-02-03,2\n", "a\n#N/A\n<NA>\nn/a\n", "a,b\n1,\n,2\n"]
for doc in docs:
    for keep in [1, 0]:
        case("read_csv", [esc(doc), keep], X(I()), lambda d: pd.read_csv(io.StringIO(doc), keep_default_na=bool(keep), na_values=None if keep else [""]), rtol=0)
case("read_dates", [esc(docs[18]), "d"], X(I()), lambda d: pd.read_csv(io.StringIO(docs[18]), parse_dates=["d"]), rtol=0)
for _ in range(15):
    d = small(6)[["k", "i", "b", "s", "t"]]
    if d.k.dtype != float:
        case("to_csv", ["NA"], d, lambda d: S(d.to_csv(index=False, na_rep="NA")), rtol=0)

# --- Order, lookup and whole tables ---
def raised(f):
    try:
        return f()
    except Exception as e:
        raise ValueError from e
for s in every:
    d = X(s)
    for up in [1, 0]:
        case("argsort", [up], d, lambda d: d.x.sort_values(ascending=bool(up), kind="stable").index.to_numpy().astype("int64"), rtol=0)
        for first in [0, 1]:
            case("col_sort", [up, first], d, lambda d: d.x.sort_values(ascending=bool(up), kind="stable", na_position="first" if first else "last"), rtol=0)
    case("hasnans", [], d, lambda d: bool(d.x.hasnans), rtol=0)
    case("first_valid", [], d, lambda d: -1 if d.x.first_valid_index() is None else d.x.first_valid_index(), rtol=0)
    case("last_valid", [], d, lambda d: -1 if d.x.last_valid_index() is None else d.x.last_valid_index(), rtol=0)
    for k in [0, 1, 3]:
        case("repeat", [k], d, lambda d: d.x.repeat(k), rtol=0)
    for keep in ["first", "last", "none"]:
        k = False if keep == "none" else keep
        case("col_duplicated", [keep], d, lambda d: d.x.duplicated(keep=k), rtol=0)
        case("col_drop_duplicates", [keep], d, lambda d: d.x.drop_duplicates(keep=k), rtol=0)
    if s.dtype.kind in "fi":
        for k in [0, 1, 3, 99]:
            case("col_nlargest", [k], d, lambda d: d.x.nlargest(k), rtol=0)
            case("col_nsmallest", [k], d, lambda d: d.x.nsmallest(k), rtol=0)
        y = pd.DataFrame({"x": s, "y": rf(len(s), 0.0) if len(s) else F()})
        if np.isfinite(s).all():
            case("dot", [], y, lambda d: float(d.x.dot(d.y)), rtol=1e-9) if len(s) and s.abs().max() < 1e9 else None
    order = s.dropna().sort_values()
    if s.dtype != bool and len(order):
        for right in [0, 1]:
            case("searchsorted", [right], X(order), lambda d, e: d.x.searchsorted(e.x, side="right" if right else "left"), X(order.sample(frac=1, random_state=1)), rtol=0)
            half = order.iloc[::2]
            case("searchsorted", [right], X(half), lambda d, e: d.x.searchsorted(e.x, side="right" if right else "left"), X(order), rtol=0)
for kind in [rf, ri, rs, rt]:
    for _ in range(12):
        n = int(rng.integers(1, 9))
        a, b, c = kind(n), kind(n), kind(n)
        m, w = rb(n), rb(n)
        case("mask", [], X(a), lambda d, e: d.x.mask(e.x), X(m), rtol=0)
        case("case_when", [], pd.DataFrame({"x": a, "y": b, "z": c}), lambda d, e: d.x.case_when([(e.x, d.y), (e.y, d.z)]), pd.DataFrame({"x": m, "y": w}), rtol=0)
        case("equals", [], X(a), lambda d, e: d.x.equals(e.x), X(b), rtol=0)
        case("equals", [], X(a), lambda d, e: d.x.equals(e.x), X(a), rtol=0)
        keys = b.drop_duplicates()
        case("map_values", [], X(a), lambda d, e: d.x.map(pd.Series(e.b.to_numpy(), index=e.a)).astype(e.b.dtype if d.x.isin(e.a).all() else float if e.b.dtype.kind in "if" else e.b.dtype), pd.DataFrame({"a": keys.reset_index(drop=True), "b": c.iloc[:len(keys)]}), rtol=0)
for _ in range(20):
    n = int(rng.integers(1, 9))
    d, e = small(n), small(n)
    case("add_prefix", ["p_"], d, lambda d: d.add_prefix("p_"), rtol=0)
    case("add_suffix", ["_s"], d, lambda d: d.add_suffix("_s"), rtol=0)
    for at in [0, 3, 8, 9]:
        case("insert", [at, "new"], d, lambda d, e: raised(lambda: (d.insert(at, "new", e.x), d)[1]), X(rs(n)), rtol=0)
    case("insert", [1, "k"], d, lambda d, e: raised(lambda: (d.insert(1, "k", e.x), d)[1]), X(rs(n)), rtol=0)
    case("reindex", ["b zz k"], d, lambda d: d.reindex(columns=["b", "zz", "k"]).astype({"zz": float}), rtol=0)
    d2 = d[["f", "i", "b", "s", "t"]]
    for inc, exc in [("number", ""), ("", "number"), ("bool str", ""), ("float64", ""), ("", "float64 bool"), ("number bool", "int64"), ("bool", "bool"), ("", "")]:
        names = lambda v: [{"bool": "bool", "str": "str"}.get(x, x) for x in v.split()] or None
        case("select_dtypes", [inc, exc], d2, lambda d: d.select_dtypes(names(inc), names(exc)), rtol=0)
    case("frame_nunique", [], d, lambda d: d.nunique().rename_axis("column").reset_index(name="nunique"), rtol=0)
    num, other = d[["f", "g", "i"]], e[["g", "i", "f"]]
    case("corrwith", ["pearson"], num, lambda d, e: d.corrwith(e).reindex(["f", "g", "i"]).rename_axis("column").reset_index(name="corr"), other, rtol=1e-7)
    case("transpose", [], num, lambda d: d.T.rename_axis("column").reset_index(), rtol=0)
    case("transpose", [], d[["s"]], lambda d: d.T.rename_axis("column").reset_index(), rtol=0)
    case("transpose", [], d[["i"]], lambda d: d.T.rename_axis("column").reset_index(), rtol=0)
    sq = pd.DataFrame({"u": rf(3, 0.1), "v": ri(3).astype(float)})
    case("frame_dot", [], num, lambda d, e: pd.DataFrame(d.to_numpy() @ e.to_numpy(), columns=e.columns), sq, rtol=1e-9)
    case("aggregate", ["sum mean min max count std var sem median prod skew kurt nunique"], num, lambda d: d.agg("sum mean min max count std var sem median prod skew kurt nunique".split()).rename_axis("statistic").reset_index(), rtol=1e-7)
    same = lambda d, e: (d.update(e), d)[1]
    case("update", [], num, same, other, rtol=0)
    case("update", [], d[["s"]], same, e[["s"]], rtol=0)
    case("update", [], d[["t"]], same, e[["t"]], rtol=0)
    plain = d[["i", "f", "b", "s", "t"]]
    for o in ["records", "columns", "split", "values", "lines"]:
        k = dict(orient="records", lines=True) if o == "lines" else dict(orient=o, index=False) if o == "split" else dict(orient=o)
        case("to_json", [o], plain, lambda d: S(d.to_json(date_format="iso", date_unit="ms", **k)), rtol=0)
    for o in ["records", "lines"]:
        doc = plain.to_json(orient="records", lines=o == "lines", date_format="iso")
        case("read_json", [esc(doc), o], X(I()), lambda d: pd.read_json(io.StringIO(doc), orient="records", lines=o == "lines", dtype=False, convert_dates=False), rtol=0)
case("to_json", ["records"], X(S("a/b", "q\"\\", "\n\r\t\b\f\x01", "é日", "😀", "")), lambda d: S(d.to_json(orient="records")), rtol=0)
for doc in ['[{"a":1,"b":"x"},{"b":null},{"c":true,"a":2.5}]', "[]", "{", "[1,2]", '[{"a":"\\u00e9"}]']:
    if doc != '[{"a":1,"b":"x"},{"b":null},{"c":true,"a":2.5}]' and doc != "[1,2]":
        case("read_json", [esc(doc), "records"], X(I()), lambda d: pd.read_json(io.StringIO(doc), orient="records", dtype=False, convert_dates=False), rtol=0)
for s in times + [edge]:
    d = X(s)
    case("dt_isocalendar", [], d, lambda d: d.x.dt.isocalendar().astype(float if d.x.isna().any() else "int64"), rtol=0)
    for a, b in [("06:00", "18:30"), ("22:00", "03:15"), ("00:00", "00:00")]:
        for inc in ["both", "left", "right", "neither"]:
            mins = lambda v: int(v[:2]) * 60 + int(v[3:])
            def between(d):
                t = d.x.fillna(pd.Timestamp("2000-01-01"))
                hit = pd.DataFrame({"r": range(len(t))}, index=pd.DatetimeIndex(t)).between_time(a, b, inclusive=inc).r
                return pd.Series(range(len(t))).isin(hit) & d.x.notna()
            case("dt_between_time", [mins(a), mins(b), inc], d, between, rtol=0)
# Found by planting bugs that the cases above did not notice.
for p in ["[A-Z]+", "[a-z]+\\d", "[^A-C]"]:
    regex_cases(p, S("abC1", "xyz", "É1", "", None))
case("str_lower", [], X(S("ΑΣΑ", "ΑΣ", "Σ", "Σ Σ", "1Σ", "ΑΣ1", "ΣΣ")), lambda d: d.x.str.lower(), rtol=0)
case("update", [], pd.DataFrame({"i": I(1, 2)}), same, pd.DataFrame({"i": F(nan, nan)}), rtol=0)
case("to_json", ["records"], X(S("\x7f\x80~")), lambda d: S(d.to_json(orient="records")), rtol=0)
for doc in ['[{"a":1},{"b":2},{"b":3},{"a":4,"b":5}]', '[{"a":null},{"a":null}]', '[{"a":null,"b":1}]', '[{"a":1,"a":2}]']:
    case("read_json", [esc(doc), "records"], X(I()), lambda d: pd.read_json(io.StringIO(doc), orient="records", dtype=False, convert_dates=False).pipe(lambda t: t.astype({c: float for c in t if t[c].isna().all()})), rtol=0)
# str.wrap and str.translate
wrap_s = S("one two three four", "superlongword here", "  spaced   out  ", "", "short", "éé éé éé", None)
for w in [1, 4, 6, 10, 40]:
    case("str_wrap", [w], X(wrap_s), lambda d: d.x.str.wrap(w), rtol=0)
trans_s = S("hello world", "abc123", "éa", "", None)
case("str_translate", ["a:X,e:,o:00,2:"], X(trans_s), lambda d: d.x.str.translate(str.maketrans({"a": "X", "e": None, "o": "00", "2": None})), rtol=0)
print("\n".join(OUT))
