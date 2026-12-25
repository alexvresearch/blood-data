"""Records randomized SciPy 1.18.1 reference results for `conform` to replay.

Usage: scipy_reference.py > scipy_cases.txt
Format (tab-separated): op, params (|), arrays (;), expected flat floats, relative tolerance.
"""
import numpy as np
from scipy import integrate, interpolate, signal, spatial, special, stats, fft

rng = np.random.default_rng(20261224)
OUT = []


def fmt(v):
    v = float(v)
    return "nan" if v != v else "inf" if v == np.inf else "-inf" if v == -np.inf else repr(v)


def case(op, params, arrays, expected, tol=1e-9):
    arrs = [" ".join(fmt(x) for x in np.asarray(a, dtype=float).ravel()) for a in arrays]
    want = " ".join(fmt(x) for x in np.asarray(expected, dtype=float).ravel())
    OUT.append("\t".join([op, "|".join(str(p) for p in params), ";".join(arrs), want, repr(tol)]))


def main():
    # special
    for _ in range(25):
        x = float(rng.uniform(0.6, 8.0))
        a = float(rng.uniform(0.5, 6.0))
        b = float(rng.uniform(0.5, 6.0))
        p = float(rng.uniform(0.05, 0.95))
        case("gamma", [], [[x]], [special.gamma(x)], 1e-10)
        case("lgamma", [], [[x]], [special.gammaln(x)], 1e-10)
        case("digamma", [], [[x]], [special.digamma(x)], 1e-9)
        case("beta", [], [[a, b]], [special.beta(a, b)], 1e-10)
        case("betainc", [], [[a, b, p]], [special.betainc(a, b, p)], 1e-10)
        case("gammainc", [], [[a, x]], [special.gammainc(a, x)], 1e-10)
        case("gammaincc", [], [[a, x]], [special.gammaincc(a, x)], 1e-10)
        case("erf", [], [[x - 4.0]], [special.erf(x - 4.0)], 1e-12)
        case("erfc", [], [[x - 4.0]], [special.erfc(x - 4.0)], 1e-12)
        case("erfinv", [], [[2.0 * p - 1.0]], [special.erfinv(2.0 * p - 1.0)], 1e-9)
        case("i0", [], [[x - 4.0]], [special.i0(x - 4.0)], 1e-6)
        case("i1", [], [[x - 4.0]], [special.i1(x - 4.0)], 1e-6)
        case("j0", [], [[x]], [special.j0(x)], 1e-6)
        case("j1", [], [[x]], [special.j1(x)], 1e-6)
        case("expit", [], [[x - 4.0]], [special.expit(x - 4.0)], 1e-12)
        case("logit", [], [[p]], [special.logit(p)], 1e-12)
        case("sinc", [], [[x - 4.0]], [np.sinc(x - 4.0)], 1e-12)
    for _ in range(15):
        n = int(rng.integers(5, 25))
        v = rng.normal(0.0, 3.0, n)
        case("logsumexp", [], [v], [special.logsumexp(v)], 1e-10)
        case("softmax", [], [v], special.softmax(v), 1e-10)
        case("log_softmax", [], [v], special.log_softmax(v), 1e-10)
    # stats
    for _ in range(25):
        x = float(rng.uniform(-4.0, 4.0))
        p = float(rng.uniform(0.01, 0.99))
        df = float(rng.integers(1, 30))
        case("norm_pdf", [], [[x]], [stats.norm.pdf(x)], 1e-12)
        case("norm_cdf", [], [[x]], [stats.norm.cdf(x)], 1e-12)
        case("norm_ppf", [], [[p]], [stats.norm.ppf(p)], 1e-9)
        case("t_cdf", [], [[x, df]], [stats.t.cdf(x, df)], 1e-10)
        case("chi2_cdf", [], [[abs(x) + 0.1, df]], [stats.chi2.cdf(abs(x) + 0.1, df)], 1e-10)
        case("gamma_cdf", [], [[abs(x) + 0.1, df * 0.3]], [stats.gamma.cdf(abs(x) + 0.1, df * 0.3)], 1e-10)
    for _ in range(20):
        n = int(rng.integers(5, 30))
        a = rng.normal(0.0, 2.0, n)
        b = rng.normal(1.0, 2.5, n)
        pos = np.abs(a) + 0.2
        mu = float(rng.uniform(-2.0, 2.0))
        case("ttest_1samp", [repr(mu)], [a], stats.ttest_1samp(a, mu), 1e-9)
        case("ttest_ind", [0], [a, b], stats.ttest_ind(a, b, equal_var=False), 1e-9)
        case("ttest_ind", [1], [a, b], stats.ttest_ind(a, b, equal_var=True), 1e-9)
        case("pearsonr", [], [a, b], stats.pearsonr(a, b), 1e-9)
        case("spearmanr", [], [a, b], stats.spearmanr(a, b), 1e-9)
        case("skew", [], [a], [stats.skew(a)], 1e-9)
        case("kurtosis", [], [a], [stats.kurtosis(a)], 1e-9)
        case("iqr", [], [a], [stats.iqr(a)], 1e-9)
        case("gmean", [], [pos], [stats.gmean(pos)], 1e-9)
        case("hmean", [], [pos], [stats.hmean(pos)], 1e-9)
        case("entropy", [], [pos], [stats.entropy(pos)], 1e-9)
        case("zscore", [], [a], stats.zscore(a), 1e-9)
        obs = np.round(np.abs(a) * 5.0 + 1.0)
        exp = np.full(n, obs.mean())
        case("chisquare", [], [obs, exp], stats.chisquare(obs, exp), 1e-9)
        case("mannwhitneyu", [], [a, b], stats.mannwhitneyu(a, b, method="asymptotic", use_continuity=False), 1e-8)
    # spatial distances
    for _ in range(20):
        d = int(rng.integers(2, 10))
        u = rng.normal(0.0, 3.0, d)
        v = rng.normal(0.0, 3.0, d)
        case("euclidean", [], [u, v], [spatial.distance.euclidean(u, v)], 1e-10)
        case("sqeuclidean", [], [u, v], [spatial.distance.sqeuclidean(u, v)], 1e-10)
        case("cityblock", [], [u, v], [spatial.distance.cityblock(u, v)], 1e-10)
        case("chebyshev", [], [u, v], [spatial.distance.chebyshev(u, v)], 1e-10)
        case("cosine_dist", [], [u, v], [spatial.distance.cosine(u, v)], 1e-10)
        case("minkowski", ["3.0"], [u, v], [spatial.distance.minkowski(u, v, 3.0)], 1e-10)
    # interpolate
    for _ in range(15):
        n = int(rng.integers(4, 12))
        xs = np.cumsum(rng.uniform(0.3, 2.0, n))
        ys = rng.normal(0.0, 3.0, n)
        qs = rng.uniform(xs[0], xs[-1], 4)
        cs = interpolate.CubicSpline(xs, ys, bc_type="natural")
        pc = interpolate.PchipInterpolator(xs, ys)
        case("cubic_spline", [], [xs, ys, qs], cs(qs), 1e-9)
        case("pchip", [], [xs, ys, qs], pc(qs), 1e-9)
    # integrate
    for _ in range(15):
        n = int(rng.integers(5, 25))
        xs = np.cumsum(rng.uniform(0.1, 1.0, n))
        ys = rng.normal(0.0, 2.0, n)
        case("trapezoid", [], [ys, xs], [np.trapezoid(ys, xs)], 1e-9)
    # signal / fft
    for n in (4, 8, 16, 5, 7, 11):
        sig = rng.normal(0.0, 2.0, n)
        spec = np.fft.fft(sig)
        case("rfft", [], [sig], np.column_stack([spec.real, spec.imag]).ravel(), 1e-9)
        ker = rng.normal(0.0, 1.0, 3)
        for mode in ("full", "same", "valid"):
            case("convolve", [mode], [sig, ker], signal.convolve(sig, ker, mode=mode), 1e-9)
            case("correlate", [mode], [sig, ker], signal.correlate(sig, ker, mode=mode), 1e-9)
    for m in (3, 7, 16):
        case("hann", [m], [], signal.windows.hann(m), 1e-10)
        case("hamming", [m], [], signal.windows.hamming(m), 1e-10)
        case("blackman", [m], [], signal.windows.blackman(m), 1e-10)
        case("bartlett", [m], [], signal.windows.bartlett(m), 1e-10)
        case("kaiser", [m, "3.5"], [], signal.windows.kaiser(m, 3.5), 1e-6)
    # --- linprog, savgol, welch, ndimage, kendalltau, ks_1samp ---
    from scipy import optimize, ndimage
    lps = [
        ([-1.0, -2.0], [[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], [4.0, 2.0, 3.0]),
        ([-3.0, -5.0], [[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]], [4.0, 12.0, 18.0]),
        ([1.0, 1.0], [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], [-2.0, 3.0, 3.0]),
        ([-2.0, -3.0, -4.0], [[3.0, 2.0, 1.0], [2.0, 5.0, 3.0]], [10.0, 15.0]),
        ([2.0, 3.0], [[-1.0, -2.0], [-2.0, -1.0]], [-4.0, -5.0]),
    ]
    for c, a_ub, b_ub in lps:
        res = optimize.linprog(c, A_ub=a_ub, b_ub=b_ub, method="highs")
        flat = [v for row in a_ub for v in row]
        case("linprog", [len(a_ub), len(c)], [c, flat, b_ub], list(res.x) + [float(res.fun)], 1e-7)
    for wlen, poly, deriv in [(5, 2, 0), (7, 2, 0), (7, 3, 1), (9, 3, 2)]:
        case("savgol_coeffs", [wlen, poly, deriv], [], signal.savgol_coeffs(wlen, poly, deriv=deriv, use="conv"), 1e-9)
    for _ in range(10):
        x = rng.normal(size=12)
        case("savgol_filter", [5, 2], [x], signal.savgol_filter(x, 5, 2, mode="nearest"), 1e-9)
        case("gaussian_filter1d", ["1.2"], [x], ndimage.gaussian_filter1d(x, 1.2, mode="reflect"), 1e-9)
        case("median_filter1d", [3], [x], ndimage.median_filter(x, size=3, mode="reflect"), 1e-9)
    for _ in range(8):
        img = rng.normal(size=(5, 6))
        flat = img.ravel()
        case("gaussian_filter2d", [5, 6, "1.0"], [flat], ndimage.gaussian_filter(img, 1.0, mode="reflect").ravel(), 1e-9)
        case("uniform_filter2d", [5, 6, 3], [flat], ndimage.uniform_filter(img, size=3, mode="reflect").ravel(), 1e-9)
        case("sobel_x", [5, 6], [flat], ndimage.sobel(img, axis=1, mode="nearest").ravel(), 1e-9)
        case("sobel_y", [5, 6], [flat], ndimage.sobel(img, axis=0, mode="nearest").ravel(), 1e-9)
        case("median_filter2d", [5, 6, 3], [flat], ndimage.median_filter(img, size=3, mode="reflect").ravel(), 1e-9)
    for _ in range(10):
        x = rng.normal(size=15)
        y = rng.normal(size=15)
        kt = stats.kendalltau(x, y, variant="b")
        case("kendalltau", [], [x, y], [kt.statistic], 1e-9)
        ks = stats.ks_1samp(x, stats.norm.cdf)
        case("ks_1samp", [], [x], [ks.statistic], 1e-9)
    for _ in range(5):
        sig = rng.normal(size=64)
        f, pxx = signal.welch(sig, fs=16.0, window="hann", nperseg=16, noverlap=8, scaling="density")
        case("welch", ["16.0", 16], [sig], list(f) + list(pxx), 1e-8)
    print("\n".join(OUT))


main()
