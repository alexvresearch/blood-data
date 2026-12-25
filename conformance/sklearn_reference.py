"""Records what scikit-learn answers, for `conform` to replay. Usage: sklearn_reference.py > sklearn_cases.txt

One case per line, tab-separated: operation, parameters (|), tables (;) as `ROWSxCOLS:v v v`,
the expected numbers in one flat list or `!` for an error, relative tolerance.
"""
import warnings
import numpy as np
from sklearn import calibration, cluster, covariance, cross_decomposition, manifold, semi_supervised, decomposition, discriminant_analysis as da, ensemble, feature_extraction as fe
from sklearn import feature_selection as fs, gaussian_process as gp, impute, isotonic, kernel_ridge, linear_model as lm, metrics as M
from sklearn import mixture, model_selection as ms, naive_bayes as nb, neighbors as ne, preprocessing as pp, svm, tree

warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261224)
OUT = []


def num(v):
    v = float(v)
    return "nan" if v != v else "inf" if v == np.inf else "-inf" if v == -np.inf else repr(v)


def flat(parts):
    if not isinstance(parts, (tuple, list)):
        parts = [parts]
    return [float(v) for p in parts for v in np.asarray(p, dtype=float).ravel()]


def case(op, params, tables, f, tol=1e-9):
    try:
        got = f()
        if got is None:
            return
        want = " ".join(num(v) for v in flat(got))
    except (ValueError, np.linalg.LinAlgError):
        want = "!"
    ts = []
    for t in tables:
        t = np.asarray(t, dtype=float)
        t = t.reshape(-1, 1) if t.ndim == 1 else t
        ts.append(f"{t.shape[0]}x{t.shape[1]}:" + " ".join(num(v) for v in t.ravel()))
    OUT.append("\t".join([op, "|".join(num(p) if isinstance(p, (int, float)) else str(p) for p in params), ";".join(ts), want, repr(tol)]))


def blobs(n, d, k, spread=1.0, digits=None):
    c = rng.normal(0, 3, (k, d))
    y = np.concatenate([np.arange(k), rng.integers(0, k, n - k)])
    rng.shuffle(y)
    x = c[y] + rng.normal(0, spread, (n, d))
    return (np.round(x, digits) if digits is not None else x), y


def line(n, d, noise=0.5):
    x = rng.normal(0, 1, (n, d)) * rng.uniform(0.2, 5, d) + rng.normal(0, 3, d)
    return x, x @ rng.normal(0, 2, d) + rng.normal(0, 4) + rng.normal(0, noise, n)


def preprocessing():
    for t in range(12):
        n, d = int(rng.integers(3, 40)), int(rng.integers(1, 6))
        x = rng.normal(0, 3, (n, d)) if t % 3 else np.round(rng.normal(0, 3, (n, d)))
        if t % 4 == 0:
            x[:, 0] = 2.5
        q = rng.normal(0, 4, (5, d))
        for a in (0, 1):
            for b in (0, 1):
                case("standard", [a, b], [x, q], lambda: (lambda s: (s.transform(q), s.inverse_transform(q)))(pp.StandardScaler(with_mean=bool(a), with_std=bool(b)).fit(x)))
                case("robust", [a, b, 0.25, 0.75], [x, q], lambda: (lambda s: (s.transform(q), s.inverse_transform(q)))(pp.RobustScaler(with_centering=bool(a), with_scaling=bool(b)).fit(x)))
        case("robust", [1, 1, 0.1, 0.8], [x, q], lambda: (lambda s: (s.transform(q), s.inverse_transform(q)))(pp.RobustScaler(quantile_range=(10, 80)).fit(x)))
        for lo, hi in ((0, 1), (-1, 1), (2, 7), (1, 1)):
            case("minmax", [lo, hi], [x, q], lambda: (lambda s: (s.transform(q), s.inverse_transform(q)))(pp.MinMaxScaler(feature_range=(lo, hi)).fit(x)))
        case("maxabs", [], [x, q], lambda: (lambda s: (s.transform(q), s.inverse_transform(q)))(pp.MaxAbsScaler().fit(x)))
        for m in ("l1", "l2", "max"):
            case("normalize", [m], [x], lambda: pp.normalize(x, m))
        case("binarize", [0.5], [x], lambda: pp.binarize(x, threshold=0.5))
        for deg in (1, 2, 3):
            for only in (0, 1):
                for bias in (0, 1):
                    case("poly", [deg, only, bias], [x], lambda: pp.PolynomialFeatures(deg, interaction_only=bool(only), include_bias=bool(bias)).fit_transform(x))
        c = rng.integers(0, 4, (n, d)) * 1.5
        qc = np.vstack([c[:3], c[-2:]])
        bad = qc.copy()
        bad[0, 0] = 99
        for z in (qc, bad):
            case("ordinal", [], [c, z], lambda: pp.OrdinalEncoder().fit(c).transform(z))
            for first in (0, 1):
                case("onehot", [first, 0], [c, z], lambda: pp.OneHotEncoder(sparse_output=False, drop="first" if first else None).fit(c).transform(z))
            case("onehot", [0, 1], [c, z], lambda: pp.OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(c).transform(z))
        for k in (2, 3, 5):
            for how in ("uniform", "quantile"):
                kw = {"quantile_method": "averaged_inverted_cdf"} if how == "quantile" else {}
                case("bins", [k, how], [x, q], lambda: pp.KBinsDiscretizer(k, encode="ordinal", strategy=how, subsample=None, **kw).fit(x).transform(q))
        for k in (2, 5, 1000):
            case("quantiles", [k], [x, q], lambda: pp.QuantileTransformer(n_quantiles=min(k, n), subsample=None).fit(x).transform(q))
        if n > 8 and t % 4:
            case("power", [], [x, q], lambda: (lambda s: (s.lambdas_, s.transform(q)))(pp.PowerTransformer().fit(x)), 1e-5)
        g = np.round(x)
        g[rng.random(g.shape) < 0.25] = np.nan
        g[0] = np.round(x[0])
        for how in ("mean", "median", "most_frequent"):
            case("impute", [how], [g, g], lambda: impute.SimpleImputer(strategy=how).fit_transform(g))
        case("impute", ["constant"], [g, g], lambda: impute.SimpleImputer(strategy="constant", fill_value=7.0).fit_transform(g))
        h = x + rng.normal(0, 0.01, x.shape)
        h[rng.random(h.shape) < 0.2] = np.nan
        h[0] = x[0] + 0.001
        for k in (1, 3):
            case("knn_impute", [k], [h, h], lambda: impute.KNNImputer(n_neighbors=k).fit_transform(h))


def settled(m, x, y, q):
    """Huber's solver can stop early: only keep answers that a second solver agrees with."""
    from scipy.optimize import minimize
    m.fit(x, y)
    d, e = x.shape[1], m.epsilon

    def loss(w):
        s, r = np.exp(w[-1]), np.abs(y - x @ w[:d] - w[d])
        return len(y) * s + np.where(r > e * s, 2 * e * r - s * e * e, r * r / s).sum() + m.alpha * w[:d] @ w[:d]

    at = np.r_[m.coef_, m.intercept_, np.log(m.scale_)]
    better = minimize(loss, at, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=20000, maxfev=20000)).x
    return (m.coef_, m.intercept_, m.predict(q)) if np.abs(better - at).max() < 1e-4 else None


def fitted(m, x, y, q):
    m.fit(x, y)
    return m.coef_, m.intercept_, m.predict(q)


def linear():
    for t in range(14):
        d = int(rng.integers(1, 7))
        n = int(rng.integers(d + 4, 60))
        x, y = line(n, d, [0.01, 0.5, 5][t % 3])
        q = rng.normal(0, 3, (4, d))
        dup = np.hstack([x, x[:, :1] * 2])
        dq = np.hstack([q, q[:, :1]])
        for b in (0, 1):
            fi = bool(b)
            case("ols", [b], [x, y, q], lambda: fitted(lm.LinearRegression(fit_intercept=fi), x, y, q), 1e-8)
            case("ols", [b], [dup, y, dq], lambda: fitted(lm.LinearRegression(fit_intercept=fi), dup, y, dq), 1e-7)
            for a in (0.01, 1.0, 50.0):
                case("ridge", [a, b], [x, y, q], lambda: fitted(lm.Ridge(alpha=a, fit_intercept=fi, solver="svd"), x, y, q), 1e-8)
                case("ridge", [a, b], [dup, y, dq], lambda: fitted(lm.Ridge(alpha=a, fit_intercept=fi, solver="svd"), dup, y, dq), 1e-8)
            for a in (0.01, 0.3, 3.0, 1000.0):
                case("lasso", [a, b], [x, y, q], lambda: fitted(lm.Lasso(alpha=a, fit_intercept=fi, tol=1e-14, max_iter=100000), x, y, q), 1e-6)
                case("enet", [a, 0.4, b], [x, y, q], lambda: fitted(lm.ElasticNet(alpha=a, l1_ratio=0.4, fit_intercept=fi, tol=1e-14, max_iter=100000), x, y, q), 1e-6)
            case("ridgecv", [b], [x, y, q], lambda: (lambda m: (*fitted(m, x, y, q), m.alpha_))(lm.RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0), fit_intercept=fi)), 1e-7)
        case("bayes", [], [x, y, q], lambda: fitted(lm.BayesianRidge(tol=1e-10, max_iter=3000), x, y, q), 1e-5)
        case("lassocv", [], [x, y, q], lambda: (lambda m: (*fitted(m, x, y, q), m.alpha_))(lm.LassoCV(alphas=[1.0, 0.3, 0.1, 0.01], cv=4, tol=1e-12, max_iter=100000)), 1e-5)
        z = y + (rng.random(n) < 0.15) * 40
        for e in (1.1, 1.35, 2.0):
            case("huber", [e, 0.0001, 1], [x, z, q], lambda: settled(lm.HuberRegressor(epsilon=e, tol=1e-9, max_iter=100000), x, z, q), 1e-3)
        s = (x - x.mean(0)) / x.std(0)
        mu = np.exp(0.4 * s[:, 0] + 0.5)
        cnt, amt = rng.poisson(mu).astype(float), mu * rng.gamma(3, 1 / 3, n)
        for a in (0.0, 0.1, 1.0):
            case("poisson", [a, 1], [s, cnt, s[:4]], lambda: fitted(lm.PoissonRegressor(alpha=a, tol=1e-11, max_iter=10000, solver="newton-cholesky"), s, cnt, s[:4]), 1e-6)
            case("gamma", [a, 1], [s, amt, s[:4]], lambda: fitted(lm.GammaRegressor(alpha=a, tol=1e-11, max_iter=10000, solver="newton-cholesky"), s, amt, s[:4]), 1e-6)
        u = np.round(rng.normal(0, 2, n), 1)
        v = u + rng.normal(0, 1, n)
        uq = np.concatenate([u[:4], [0.05, -50, 50]])
        for up in (0, 1):
            case("isotonic", [up], [u, v, uq], lambda: isotonic.IsotonicRegression(increasing=bool(up)).fit(u, v).predict(uq))
    for t in range(16):
        k, d = 2 + t % 3, int(rng.integers(1, 5))
        n = int(rng.integers(12, 60))
        x, y = blobs(n, d, k, 2.0)
        y = np.array([-3, 0, 7, 8])[y]
        q = rng.normal(0, 3, (4, d))
        for b in (0, 1):
            fi = bool(b)
            for c in (0.05, 1.0, 20.0):
                case("logistic", [c, b], [x, y, q], lambda: (lambda m: (m.coef_, m.intercept_, m.predict_proba(q), m.predict(q)))(lm.LogisticRegression(C=c, fit_intercept=fi, tol=1e-12, max_iter=100000, solver="lbfgs" if k > 2 else "newton-cholesky").fit(x, y)), 1e-5)
                case("linearsvc", [c, b], [x, y, q], lambda: (lambda m: (m.coef_, m.intercept_ + np.zeros(len(m.coef_)), m.predict(q)))(svm.LinearSVC(C=c, fit_intercept=fi, tol=1e-12, max_iter=1000000, dual=False).fit(x, y)), 1e-5)
            case("ridge_class", [1.0, b], [x, y, q], lambda: (lambda m: (m.coef_, m.intercept_ + np.zeros(len(np.atleast_2d(m.coef_))), m.predict(q)))(lm.RidgeClassifier(fit_intercept=fi, solver="svd").fit(x, y)), 1e-8)


def metrics():
    for t in range(40):
        n = int(rng.integers(2, 60))
        a = rng.normal(0, 3, n)
        b = a + rng.normal(0, 1, n) if t % 5 else a.copy()
        if t % 7 == 0:
            a = np.full(n, 2.0)
        pa, pb = np.abs(a) + 0.1, np.abs(b) + 0.2
        for op, f in dict(mse=M.mean_squared_error, rmse=M.root_mean_squared_error, mae=M.mean_absolute_error, mape=M.mean_absolute_percentage_error, medae=M.median_absolute_error,
                          maxerr=M.max_error, r2=M.r2_score, evs=M.explained_variance_score).items():
            case(op, [], [a, b], lambda: f(a, b))
        for op, f in dict(msle=M.mean_squared_log_error, poisson_dev=M.mean_poisson_deviance, gamma_dev=M.mean_gamma_deviance).items():
            case(op, [], [pa, pb], lambda: f(pa, pb))
            case(op, [], [a, b], lambda: f(a, b))
        for al in (0.1, 0.9):
            case("pinball", [al], [a, b], lambda: M.mean_pinball_loss(a, b, alpha=al))
        k = 2 + t % 3
        u = rng.integers(0, k, n)
        v = np.where(rng.random(n) < 0.7, u, rng.integers(0, k, n))
        case("confusion", [], [u, v], lambda: M.confusion_matrix(u, v))
        for op, f in dict(accuracy=M.accuracy_score, zero_one=M.zero_one_loss, balanced=M.balanced_accuracy_score, mcc=M.matthews_corrcoef).items():
            case(op, [], [u, v], lambda: f(u, v))
        if len(set(u) | set(v)) > 1:
            case("kappa", [], [u, v], lambda: M.cohen_kappa_score(u, v))
        for avg in ("micro", "macro", "weighted") + (("binary",) if k == 2 and 1 in set(u) | set(v) else ()):
            for be in (0.5, 1.0, 2.0):
                case("prf", [avg, be], [u, v], lambda: M.precision_recall_fscore_support(u, v, average=avg, beta=be, zero_division=0)[:3])
            case("jaccard", [avg], [u, v], lambda: M.jaccard_score(u, v, average=avg, zero_division=0))
        w = rng.integers(0, 2, n)
        s = np.round(rng.normal(0, 1, n) + w, 1 if t % 2 else 9)
        if len(set(w)) == 2:
            case("roc", [], [w, s], lambda: M.roc_curve(w, s))
            case("roc_auc", [], [w, s], lambda: M.roc_auc_score(w, s))
            case("pr_curve", [], [w, s], lambda: M.precision_recall_curve(w, s))
            case("avg_precision", [], [w, s], lambda: M.average_precision_score(w, s))
            p = 1 / (1 + np.exp(-s))
            case("brier", [], [w, p], lambda: M.brier_score_loss(w, p))
            case("hinge", [], [w, s], lambda: M.hinge_loss(w, s))
        if len(set(u)) == k:
            p = rng.dirichlet(np.ones(k), n)
            case("log_loss", [], [u, p], lambda: M.log_loss(u, p))
            if k > 2:
                case("roc_ovr", [], [u, p], lambda: M.roc_auc_score(u, p, multi_class="ovr"))
        for op, f in dict(rand=M.rand_score, ari=M.adjusted_rand_score, fmi=M.fowlkes_mallows_score, mi=M.mutual_info_score, hcv=M.homogeneity_completeness_v_measure,
                          nmi=M.normalized_mutual_info_score, ami=M.adjusted_mutual_info_score).items():
            case(op, [], [u, v], lambda: f(u, v), 1e-8)
        x = rng.normal(0, 1, (n, 3)) + u[:, None]
        if len(set(u)) < n:
            for op, f in dict(silhouette=M.silhouette_samples, ch=M.calinski_harabasz_score, db=M.davies_bouldin_score).items():
                case(op, [], [x, u], lambda: f(x, u), 1e-8)


def selection():
    for t in range(12):
        n = int(rng.integers(8, 40))
        y = rng.integers(0, 2 + t % 3, n)
        g = rng.integers(0, 6, n)
        x = np.abs(rng.normal(0, 1, (n, 4)) + y[:, None] * [0, 0.5, 1, 2])
        x[:, 0] = 1 if t % 3 == 0 else x[:, 0]
        marks = lambda it: [np.isin(np.arange(n), te) * 2 + np.isin(np.arange(n), tr) for tr, te in it]
        for k in (2, 3, 5):
            case("kfold", [k], [y], lambda: marks(ms.KFold(k).split(y)))
            if np.bincount(y)[np.bincount(y) > 0].max() >= k:
                case("stratified", [k], [y], lambda: marks(ms.StratifiedKFold(k).split(x, y)))
            case("group", [k], [g], lambda: marks(ms.GroupKFold(k).split(x, y, g)))
            for gap in (0, 2):
                case("series", [k, gap], [y], lambda: marks(ms.TimeSeriesSplit(k, gap=gap).split(y)))
        case("loo", [], [y], lambda: marks(ms.LeaveOneOut().split(y)))
        for th in (0.0, 0.3):
            case("variance", [th], [x], lambda: fs.VarianceThreshold(th).fit(x).get_support(indices=True))
        if t % 3 and len(set(y)) > 1:
            r = x[:, 1] * 2 + rng.normal(0, 1, n)
            case("f_classif", [], [x, y], lambda: fs.f_classif(x, y), 1e-8)
            case("f_regression", [], [x, r], lambda: fs.f_regression(x, r), 1e-8)
            case("chi2", [], [x, y], lambda: fs.chi2(x, y), 1e-8)
            for k in (1, 2, 4):
                case("kbest", [k], [x, y], lambda: fs.SelectKBest(fs.f_classif, k=k).fit(x, y).get_support(indices=True))
            case("cross_val", [4], [x, r], lambda: ms.cross_val_score(lm.Ridge(solver="svd"), x, r, cv=4), 1e-8)


def near(m, x, y, q):
    m.fit(x, y)
    return m.predict_proba(q), m.predict(q)


def neighbours():
    for t in range(14):
        k, d, n = 2 + t % 3, int(rng.integers(1, 5)), int(rng.integers(12, 60))
        x, y = blobs(n, d, k, 2.0)
        q = np.vstack([rng.normal(0, 3, (6, d)), x[:2]])
        r = rng.normal(0, 1, n)
        for m, kw in (("euclidean", {}), ("manhattan", {}), ("chebyshev", {}), ("minkowski", {"p": 3}), ("cosine", {})):
            if m == "cosine" and d == 1:
                continue
            case("pairwise", [m], [x, q[:6]], lambda: M.pairwise_distances(x, q[:6], metric=m, **kw), 1e-7)
            for nn in (1, 4):
                w0 = "uniform"
                for w in ("uniform", "distance"):
                    if m == "cosine" and w == "distance":
                        continue
                    case("knn", [m, nn, w], [x, y, q], lambda: near(ne.KNeighborsClassifier(nn, weights=w, metric=m, algorithm="brute" if m == "cosine" else "kd_tree", **kw), x, y, q), 1e-7)
                    case("knn_reg", [m, nn, w], [x, r, q], lambda: ne.KNeighborsRegressor(nn, weights=w, metric=m, algorithm="brute" if m == "cosine" else "kd_tree", **kw).fit(x, r).predict(q), 1e-7)
        case("neighbors", [3], [x, q], lambda: ne.NearestNeighbors(n_neighbors=3).fit(x).kneighbors(q))
        case("centroid", [], [x, y, q], lambda: (lambda m: (m.centroids_, m.predict(q)))(ne.NearestCentroid().fit(x, y)))
        case("lof", [5], [x], lambda: ne.LocalOutlierFactor(5).fit(x).negative_outlier_factor_, 1e-7)
        for h in (0.5, 2.0):
            case("kde", [h], [x, q], lambda: ne.KernelDensity(bandwidth=h, rtol=0, atol=0).fit(x).score_samples(q), 1e-7)
        case("gnb", [], [x, y, q], lambda: near(nb.GaussianNB(), x, y, q))
        c = rng.poisson(np.exp(0.3 * x - 0.2 * y[:, None])).clip(0, 50)
        qc = rng.poisson(2, (4, d))
        for a in (0.1, 1.0):
            case("mnb", [a], [c, y, qc], lambda: near(nb.MultinomialNB(alpha=a), c, y, qc))
            case("bnb", [a], [c, y, qc], lambda: near(nb.BernoulliNB(alpha=a), c, y, qc))
            if d > 1:
                case("cnb", [a], [c, y, qc], lambda: near(nb.ComplementNB(alpha=a), c, y, qc))
        case("lda", [], [x, y, q], lambda: near(da.LinearDiscriminantAnalysis(), x, y, q), 1e-7)
        if np.bincount(y).min() > d + 1:
            for p in (0.0, 0.3):
                case("qda", [p], [x, y, q], lambda: near(da.QuadraticDiscriminantAnalysis(reg_param=p), x, y, q), 1e-7)


def steady(f):
    """Equally good splits are drawn at random: only keep answers that every seed gives."""
    a = flat(f(0))
    return a if all(np.allclose(a, flat(f(s)), rtol=1e-9) for s in range(1, 6)) else None


def trees():
    for t in range(16):
        # One column, so that no two columns can tie, and values that are exact in 32 bits.
        n, k = int(rng.integers(10, 80)), 2 + t % 3
        x = rng.permutation(4 * n)[:n].reshape(-1, 1) / 8
        y = (np.floor(x[:, 0] / (n / 6)).astype(int) + (rng.random(n) < 0.2)) % k
        r = np.sin(x[:, 0] / n * 6) + rng.normal(0, 0.3, n)
        q = (rng.permutation(4 * n)[:8] / 8 + 0.0625).reshape(-1, 1)
        w = rng.integers(1, 4, n).astype(float)
        for dep in (1, 2, 3, 1000):
            for leaf in (1, 4):
                for c in ("gini", "entropy"):
                    case("tree", [c, dep, 2, leaf, 0.0], [x, y, q], lambda: near(tree.DecisionTreeClassifier(criterion=c, max_depth=dep, min_samples_leaf=leaf), x, y, q))
                case("tree_reg", [dep, 2, leaf, 0.0], [x, r, q], lambda: tree.DecisionTreeRegressor(max_depth=dep, min_samples_leaf=leaf).fit(x, r).predict(q))
        case("tree", ["gini", 1000, 10, 1, 0.02], [x, y, q], lambda: near(tree.DecisionTreeClassifier(min_samples_split=10, min_impurity_decrease=0.02), x, y, q))
        case("tree_reg", [1000, 10, 1, 0.02], [x, r, q], lambda: tree.DecisionTreeRegressor(min_samples_split=10, min_impurity_decrease=0.02).fit(x, r).predict(q))
        case("tree_weighted", [3], [x, y, q, w], lambda: tree.DecisionTreeClassifier(max_depth=3).fit(x, y, sample_weight=w).predict_proba(q))
        # Several columns with large leaves: ties are then unlikely.
        x = np.round(rng.normal(0, 4, (120, 4)) * 1024) / 1024
        y = ((x[:, 0] + rng.normal(0, 2, 120) > 0).astype(int) + (x[:, 2] > 2)) % k
        r = x[:, 1] * x[:, 3] + rng.normal(0, 1, 120)
        q = np.round(rng.normal(0, 4, (8, 4)) * 1024) / 1024
        for dep in (2, 4):
            case("tree", ["gini", dep, 2, 9, 0.0], [x, y, q], lambda: steady(lambda s: near(tree.DecisionTreeClassifier(max_depth=dep, min_samples_leaf=9, random_state=s), x, y, q)))
            case("tree_reg", [dep, 2, 9, 0.0], [x, r, q], lambda: steady(lambda s: tree.DecisionTreeRegressor(max_depth=dep, min_samples_leaf=9, random_state=s).fit(x, r).predict(q)))
            case("importance", [dep, 9], [x, r], lambda: steady(lambda s: tree.DecisionTreeRegressor(max_depth=dep, min_samples_leaf=9, random_state=s).fit(x, r).feature_importances_))
        for ne_, lr in ((1, 1.0), (10, 0.1), (25, 0.3)):
            case("boost_reg", [ne_, lr, 2, 9], [x, r, q], lambda: steady(lambda s: ensemble.GradientBoostingRegressor(n_estimators=ne_, learning_rate=lr, max_depth=2, min_samples_leaf=9, criterion="squared_error", random_state=s).fit(x, r).predict(q)), 1e-7)
            case("boost", [ne_, lr, 2, 9], [x, y, q], lambda: steady(lambda s: near(ensemble.GradientBoostingClassifier(n_estimators=ne_, learning_rate=lr, max_depth=2, min_samples_leaf=9, criterion="squared_error", random_state=s), x, y, q)), 1e-6)
        case("ada", [10, 0.5], [x, y, q], lambda: steady(lambda s: (lambda m: (m.estimator_weights_, m.predict(q)))(ensemble.AdaBoostClassifier(n_estimators=10, learning_rate=0.5, random_state=s).fit(x, y))), 1e-7)


def kernels():
    for t in range(12):
        k, d, n = 2 + t % 3, int(rng.integers(1, 4)), int(rng.integers(12, 40))
        x, y = blobs(n, d, k, 1.5)
        r = np.sin(x[:, 0]) + rng.normal(0, 0.2, n)
        q = rng.normal(0, 3, (5, d))
        for name, g, deg, c0 in (("linear", 1, 3, 0), ("rbf", 0.3, 3, 0), ("rbf", "scale", 3, 0), ("poly", 0.2, 2, 1.0), ("sigmoid", 0.05, 3, 0.1)):
            for c in (0.3, 5.0):
                kw = dict(C=c, kernel=name, gamma=g, degree=deg, coef0=c0, tol=1e-10)
                gg = -1.0 if g == "scale" else g
                if name != "sigmoid":
                    case("svc", [c, name, gg, deg, c0], [x, y, q], lambda: (lambda m: (np.sort(m.support_) if name == "rbf" else [], m.predict(q)) + ((m.decision_function(q),) if k == 2 else ()))(svm.SVC(**kw).fit(x, y)), 1e-4)
                    case("svr", [c, name, gg, deg, c0, 0.1], [x, r, q], lambda: svm.SVR(epsilon=0.1, **kw).fit(x, r).predict(q), 1e-3)
            if g != "scale":
                case("kernel", [name, g, deg, c0], [x, q], lambda: M.pairwise.pairwise_kernels(x, q, metric=name, filter_params=True, gamma=g, degree=deg, coef0=c0))
                if name != "sigmoid":
                    case("kernel_ridge", [0.5, name, g, deg, c0], [x, r, q], lambda: kernel_ridge.KernelRidge(alpha=0.5, kernel=name, gamma=g, degree=deg, coef0=c0).fit(x, r).predict(q), 1e-7)
                if name in ("rbf", "poly"):
                    case("kernel_pca", [2, name, g, deg, c0], [x], lambda: decomposition.KernelPCA(2, kernel=name, gamma=g, degree=deg, coef0=c0, eigen_solver="dense").fit_transform(x), 1e-6)
        for ls in (0.7, 2.0):
            case("gp", [ls, 0.01], [x, r, q], lambda: (lambda m: (*m.predict(q, return_std=True), m.log_marginal_likelihood_value_))(gp.GaussianProcessRegressor(gp.kernels.RBF(ls), alpha=0.01, optimizer=None).fit(x, r)), 1e-7)


def renumber(l):
    seen = {}
    return [seen.setdefault(v, len(seen)) for v in l]


def clusters():
    for t in range(14):
        k, d, n = 2 + t % 4, int(rng.integers(1, 5)), int(rng.integers(15, 60))
        x, y = blobs(n, d, k, 1.0)
        q = rng.normal(0, 3, (5, d))
        c = x[rng.permutation(n)[:k]]
        case("kmeans", [k], [x, c, q], lambda: (lambda m: (m.cluster_centers_, m.labels_, m.inertia_, m.predict(q), m.transform(q)))(cluster.KMeans(k, init=c, n_init=1, algorithm="lloyd").fit(x)), 1e-7)
        for eps in (0.4, 1.0, 2.0):
            for m in (2, 5):
                case("dbscan", [eps, m], [x], lambda: cluster.DBSCAN(eps=eps, min_samples=m).fit(x).labels_)
        for l in ("ward", "complete", "average", "single"):
            case("agglo", [k, l], [x], lambda: renumber(cluster.AgglomerativeClustering(k, linkage=l).fit(x).labels_))
        for h in (1.5, 3.0):
            case("meanshift", [h], [x], lambda: (lambda m: (m.cluster_centers_, m.labels_))(cluster.MeanShift(bandwidth=h).fit(x)), 1e-7)
        for cov, name in (("full", "full"), ("diag", "diag"), ("spherical", "spherical")):
            if n > 30 and d > 1:
                km = cluster.KMeans(k, init=c, n_init=1).fit(x).labels_
                case("gmm_scores", [k, cov], [x, c, q], lambda: gmm(x, c, km, cov, q), 1e-5)
        r = min(n, d)
        for w in (0, 1):
            case("pca", [r, w], [x, q], lambda: (lambda m: (m.components_, m.explained_variance_, m.explained_variance_ratio_, m.singular_values_, m.transform(q), m.inverse_transform(m.transform(q))))(pca(x, r, w)), 1e-7)
        if d > 1:
            case("svd", [d - 1], [x, q], lambda: svd(x, d - 1, q), 1e-7)
            a = np.abs(x)
            w0, h0 = np.abs(rng.normal(1, 0.3, (n, 2))), np.abs(rng.normal(1, 0.3, (2, d)))
            case("nmf", [50, 1e-12], [a, w0, h0], lambda: decomposition.non_negative_factorization(a, w0.copy(), h0.copy(), n_components=2, init="custom", max_iter=50, tol=1e-12)[:2], 1e-7)


def turned(c):
    return np.sign(c[np.arange(len(c)), np.argmax(np.abs(c), axis=1)])


def pca(x, r, w):
    m = decomposition.PCA(r, whiten=bool(w), svd_solver="full").fit(x)
    m.components_ = m.components_ * turned(m.components_)[:, None]
    return m


def svd(x, k, q):
    m = decomposition.TruncatedSVD(k, algorithm="arpack", random_state=0).fit(x)
    s = turned(m.components_)
    return m.components_ * s[:, None], m.singular_values_, m.transform(q) * s


def gmm(x, c, labels, cov, q):
    k = len(c)
    r = np.eye(k)[labels]
    m = mixture.GaussianMixture(k, covariance_type=cov, max_iter=100)
    w0 = r.sum(0) / len(x)
    mu = (r.T @ x) / r.sum(0)[:, None]
    full = np.stack([(x - mu[j]).T @ ((x - mu[j]) * r[:, j:j + 1]) / r[:, j].sum() + 1e-6 * np.eye(x.shape[1]) for j in range(k)])
    if cov == "full":
        p = np.linalg.inv(full)
    elif cov == "diag":
        p = 1 / np.stack([np.diag(f) for f in full])
    else:
        p = 1 / np.array([np.diag(f).mean() for f in full])
    m = mixture.GaussianMixture(k, covariance_type=cov, weights_init=w0, means_init=c, precisions_init=p).fit(x)
    return m.weights_, m.means_, m.predict_proba(q), m.score_samples(q), m.predict(q)


def words():
    v = ["the", "cat", "sat", "on", "a", "mat", "Dog", "dog", "it's", "über", "x1", "y_z", "Cat,", "end.", "Straße", "42"]
    for t in range(30):
        docs = [" ".join(rng.choice(v, int(rng.integers(1, 9)))) for _ in range(int(rng.integers(2, 7)))]
        for lo, hi in ((1, 1), (1, 2), (2, 2)):
            for low in (0, 1):
                for mn, mx, b in ((1, 1.0, 0), (2, 1.0, 0), (1, 0.6, 1)):
                    text = "~".join(docs)
                    case("count", [low, lo, hi, mn, mx, b, text], [], lambda: fe.text.CountVectorizer(lowercase=bool(low), ngram_range=(lo, hi), min_df=mn, max_df=mx, binary=bool(b)).fit_transform(docs).toarray())
        c = rng.poisson(0.8, (6, 5))
        for norm in ("l1", "l2", "none"):
            for idf, smooth, sub in ((1, 1, 0), (1, 1, 1), (0, 1, 0)):
                case("tfidf", [norm, idf, smooth, sub], [c], lambda: fe.text.TfidfTransformer(norm=None if norm == "none" else norm, use_idf=bool(idf), smooth_idf=bool(smooth), sublinear_tf=bool(sub)).fit_transform(c).toarray())


def more():
    for t in range(12):
        d = int(rng.integers(2, 6))
        n = int(rng.integers(2 * d + 6, 50))
        k = 2 + t % 3
        x, y = blobs(n, d, k, 1.5)
        q = rng.normal(0, 3, (4, d))
        xx, r = line(n, d)
        qq = rng.normal(0, 3, (4, d))
        amt = np.exp(0.3 * (xx[:, 0] - xx[:, 0].mean())).clip(0.01, 50) * rng.gamma(2, 0.5, n) * (rng.random(n) < 0.8)
        s = (xx - xx.mean(0)) / xx.std(0)
        for p in (1.2, 1.5, 1.9):
            case("tweedie", [0.1, p], [s, amt, s[:4]], lambda: fitted(lm.TweedieRegressor(power=p, alpha=0.1, link="log", tol=1e-11, max_iter=10000, solver="newton-cholesky"), s, amt, s[:4]), 1e-5)
        for e in (0.0, 0.5):
            case("linearsvr", [1.0, e], [s, r, s[:4]], lambda: fitted(svm.LinearSVR(C=1.0, epsilon=e, loss="squared_epsilon_insensitive", dual=False, tol=1e-12, max_iter=1000000), s, r, s[:4]), 1e-5)
        for m in range(1, d + 1):
            case("omp", [m], [xx, r, qq], lambda: fitted(lm.OrthogonalMatchingPursuit(n_nonzero_coefs=m), xx, r, qq), 1e-7)
            case("pls", [m], [xx, r, qq], lambda: (lambda f: (f.coef_, f.intercept_, f.predict(qq)))(cross_decomposition.PLSRegression(m, tol=1e-12).fit(xx, r)), 1e-7)
        for it, tol in ((1, 0.001), (7, 0.001), (1000, 0.001)):
            case("perceptron", [it, tol], [x, y, q], lambda: (lambda m: (m.coef_, m.intercept_, m.predict(q)))(lm.Perceptron(max_iter=it, tol=tol, shuffle=False).fit(x, y)), 1e-8)
        for nu in (0.1, 0.5):
            case("oneclass", [nu, "rbf", 0.2, 3, 0], [x, q], lambda: svm.OneClassSVM(nu=nu, gamma=0.2, tol=1e-10).fit(x).decision_function(q), 1e-4)
        for how, est in (("empirical", covariance.EmpiricalCovariance()), ("fixed", covariance.ShrunkCovariance(shrinkage=0.2)), ("lw", covariance.LedoitWolf()), ("oas", covariance.OAS())):
            case("covariance", [how], [x, q], lambda: (lambda m: (m.location_, m.covariance_, m.mahalanobis(q)))(est.fit(x)), 1e-8)
        dist = M.pairwise_distances(x + rng.normal(0, 0.01, x.shape))
        np.fill_diagonal(dist, 0)
        case("mds", [2], [dist], lambda: facing(manifold.ClassicalMDS(2, metric="precomputed").fit_transform(dist)), 1e-6)
        one = rng.normal(0, 1, (n, d))
        nn = int(n // 2)
        case("isomap", [nn, 2], [one], lambda: facing(manifold.Isomap(n_neighbors=nn, n_components=2, eigen_solver="dense").fit_transform(one)), 1e-5)
        case("spectral", [2, 0.1], [one], lambda: facing(manifold.SpectralEmbedding(2, affinity="rbf", gamma=0.1, eigen_solver="arpack", random_state=0).fit_transform(one)), 1e-5)
        for nk in (3, 5):
            case("trust", [nk], [one, one[:, :1]], lambda: manifold.trustworthiness(one, one[:, :1], n_neighbors=nk))
        part = np.where(rng.random(n) < 0.6, -1, y)
        part[:k] = y[:k]
        for g in (0.3, 2.0):
            case("propagate", [g], [x, part], lambda: (lambda m: (m.transduction_, m.label_distributions_))(semi_supervised.LabelPropagation(gamma=g).fit(x, part)), 1e-7)
            case("spread", [g], [x, part], lambda: (lambda m: (m.transduction_, m.label_distributions_))(semi_supervised.LabelSpreading(gamma=g).fit(x, part)), 1e-7)
        w0 = rng.normal(0, 1, (d, d))
        u = rng.uniform(-1, 1, (n, d)) @ rng.normal(0, 1, (d, d))
        ica = decomposition.FastICA(d, w_init=w0, whiten="unit-variance", whiten_solver="svd").fit(u)
        if ica.n_iter_ < 200:  # Otherwise it stopped short of an answer.
            case("ica", [], [u, w0], lambda: ica.transform(u), 1e-5)
        for w in ("uniform", "distance"):
            for rad in (4.0, 30.0):
                case("radius", [rad, w], [x, y, q], lambda: ne.RadiusNeighborsClassifier(rad, weights=w).fit(x, y).predict(q))
                if rad == 30.0:
                    case("radius_reg", [rad, w], [x, r, q], lambda: ne.RadiusNeighborsRegressor(rad, weights=w).fit(x, r).predict(q))
        c = rng.integers(0, 4, (n, d))
        case("catnb", [1.0], [c, y, c[:5]], lambda: near(nb.CategoricalNB(), c, y, c[:5]))
        # scores
        a, b = np.abs(r) + 0.1, np.abs(r + rng.normal(0, 1, n)) + 0.1
        case("rmsle", [], [a, b], lambda: M.root_mean_squared_log_error(a, b))
        for p in (-1.0, 0.0, 1.0, 1.5, 2.0, 3.0, 0.5):
            case("tweedie_dev", [p], [a, b], lambda: M.mean_tweedie_deviance(a, b, power=p))
            case("d2_tweedie", [p], [a, b], lambda: M.d2_tweedie_score(a, b, power=p))
        for al in (0.1, 0.5, 0.9):
            case("d2_pinball", [al], [a, b], lambda: M.d2_pinball_score(a, b, alpha=al))
        if k > 2:
            pr = rng.dirichlet(np.ones(k), n)
            for top in (1, 2):
                case("topk", [top], [y, pr], lambda: M.top_k_accuracy_score(y, pr, k=top))
        gain, sc = rng.integers(0, 4, (5, d)).astype(float), np.round(rng.normal(0, 1, (5, d)), 1)
        for top in (2, 100):
            case("dcg", [top], [gain, sc], lambda: M.dcg_score(gain, sc, k=top))
            case("ndcg", [top], [gain, sc], lambda: M.ndcg_score(gain, sc, k=top))
        hot = rng.integers(0, 2, (6, d))
        sc = np.round(rng.normal(0, 1, (6, d)), 1)
        case("label_ranking", [], [hot, sc], lambda: (M.coverage_error(hot, sc), M.label_ranking_average_precision_score(hot, sc), M.label_ranking_loss(hot, sc)))
        w = np.r_[0, 1, rng.integers(0, 2, n - 2)]
        g = np.where(rng.random(n) < 0.7, w, 1 - w)
        case("odds", [], [w, g], lambda: M.class_likelihood_ratios(w, g))
        case("pairs", [], [y, g], lambda: M.pair_confusion_matrix(y, g))
        pr = np.round(rng.random(n), 2)
        for bins in (3, 5):
            case("calibration", [bins], [w, pr], lambda: calibration.calibration_curve(w, pr, n_bins=bins))
        pv = np.round(rng.random(12) ** 4, 4)
        for al in (0.05, 0.3):
            f = lambda ps: (lambda X, y: ps)
            for op, cls in (("fpr", fs.SelectFpr), ("fwe", fs.SelectFwe), ("fdr", fs.SelectFdr)):
                case(op, [al], [pv], lambda: cls(lambda X, y: (1 - pv, pv), alpha=al).fit(np.zeros((3, 12)), [0, 1, 1]).get_support(indices=True))
    # One cluster, or one row in each.
    same, split, half = np.zeros(6, int), np.arange(6), np.array([0, 0, 0, 1, 1, 1])
    for a in (same, split, half):
        for b in (same, split, half):
            for op, f in dict(rand=M.rand_score, ari=M.adjusted_rand_score, fmi=M.fowlkes_mallows_score, mi=M.mutual_info_score, hcv=M.homogeneity_completeness_v_measure,
                              nmi=M.normalized_mutual_info_score, ami=M.adjusted_mutual_info_score).items():
                if not 0 < abs(np.max(f(a, b))) < 1e-12:  # Zero but for rounding.
                    case(op, [], [a, b], lambda: f(a, b), 1e-8)


def facing(e):
    return e * np.sign(e[np.argmax(np.abs(e), axis=0), np.arange(e.shape[1])])


def extras():
    from sklearn import dummy, kernel_approximation as ka, multiclass
    from sklearn.cluster import OPTICS, AffinityPropagation, cluster_optics_dbscan
    from sklearn.linear_model import lars_path
    kw = dict(tol=1e-13, max_iter=100000)
    for t in range(14):
        n, d, k = int(rng.integers(12, 40)), int(rng.integers(2, 6)), 2 + t % 3
        x, y = blobs(n, d, k, 2.0)
        u, v = line(n, d)
        q = rng.normal(0, 3, (6, d))
        # Scores
        a, b = rng.integers(0, 2, (n, 3)), rng.integers(0, 2, (n, 3))
        case("hamming", [], [a, b], lambda: M.hamming_loss(a, b))
        g = np.where(rng.random(n) < 0.6, y, rng.integers(0, k, n))
        case("multi_confusion", [], [y, g], lambda: M.multilabel_confusion_matrix(y, g))
        w = np.r_[0, 1, rng.integers(0, 2, n - 2)]
        s = np.round(rng.normal(0, 1, n) + w * (t % 4), 1)
        case("at_thresholds", [], [w, s], lambda: M.confusion_matrix_at_thresholds(y_true=w, y_score=s))
        case("det", [], [w, s], lambda: M.det_curve(w, s))
        case("det", [], [w * 0 + 1, s], lambda: M.det_curve(w * 0 + 1, s, pos_label=1))
        pr = rng.dirichlet(np.ones(k), n)
        case("d2_probs", [], [y, pr], lambda: (M.d2_log_loss_score(y, pr), M.d2_brier_score(y, pr)))
        h, hq = x.copy(), q.copy()
        h[rng.random(h.shape) < 0.4] = np.nan
        hq[rng.random(hq.shape) < 0.4] = np.nan
        case("nan_distances", [], [h, hq], lambda: M.pairwise.nan_euclidean_distances(h, hq))
        for m in ("euclidean", "manhattan"):
            case("nearest_of", [m], [x, q], lambda: M.pairwise_distances_argmin_min(x, q, metric=m))
        # Linear models
        z = u[:, :1] * 0.7 + rng.normal(0, 0.3, (n, 2))
        c = np.hstack([u, z])
        for icept in (True, False):
            f = lambda m, X: (lambda e: (e.coef_, e.intercept_, e.predict(X[:4])))(m.fit(X, v))
            case("ard", [icept], [c, v], lambda: f(lm.ARDRegression(fit_intercept=icept), c), 1e-5)
            for steps in (1, 2, 500):
                if steps == 500 and not np.allclose(lm.Lars(fit_intercept=icept).fit(c, v).coef_, lm.LinearRegression(fit_intercept=icept).fit(c, v).coef_):
                    continue  # It can stop one step before the least squares solution.
                case("lars", [steps, icept], [c, v], lambda: f(lm.Lars(n_nonzero_coefs=steps, fit_intercept=icept), c), 1e-6)
            for al in (0.0, 0.05, 0.5, 3.0, 1000.0):
                case("lasso_lars", [al, icept], [c, v], lambda: f(lm.LassoLars(alpha=al, fit_intercept=icept), c), 1e-6)
            for crit in ("aic", "bic"):
                case("lars_ic", [crit == "bic", icept], [c, v], lambda: (lambda e: (e.coef_, e.intercept_, e.alpha_, e.criterion_))(lm.LassoLarsIC(criterion=crit, fit_intercept=icept).fit(c, v)), 1e-6)
        case("lars_path", [], [c, v], lambda: (lambda r: (r[0], r[2].T))(lars_path(c, v, method="lasso")), 1e-6)
        ys = np.column_stack([v, u @ rng.normal(0, 1, d) + rng.normal(0, 1, n), rng.normal(0, 1, n)])
        for al, l1 in ((0.1, 0.5), (1.0, 1.0), (2.0, 0.2), (100.0, 1.0)):
            case("multitask", [al, l1], [u, ys], lambda: (lambda e: np.column_stack([e.coef_, e.intercept_]))(lm.MultiTaskElasticNet(alpha=al, l1_ratio=l1, **kw).fit(u, ys)), 1e-6)
        # Encoders
        case("label_binarizer", [], [y, np.r_[y[:4], 9]], lambda: (lambda e: (e.transform(np.r_[y[:4], 9]), e.inverse_transform(e.transform(y))))(pp.LabelBinarizer().fit(y))) if k > 2 else None
        case("label_binarizer", [], [y, y[:5]], lambda: (lambda e: (e.transform(y[:5]), e.inverse_transform(e.transform(y))))(pp.LabelBinarizer().fit(y)))
        sets = [sorted(set(rng.integers(0, 6, int(rng.integers(0, 4))).tolist())) for _ in range(5)] + [[1, 2]]
        case("multilabel_binarizer", ["~".join(" ".join(map(str, r)) for r in sets)], [], lambda: pp.MultiLabelBinarizer().fit_transform(sets))
        holes = x.copy()
        holes[rng.random(holes.shape) < 0.15] = np.nan
        if np.isnan(holes).any():
            case("missing", [], [holes, holes[:5]], lambda: impute.MissingIndicator().fit(holes).transform(holes[:5]))
        cat = rng.integers(0, 4, (n, 2)).astype(float)
        cq = np.vstack([cat[:4], [[9, 1]]])
        for sm in ("auto", 0.0, 3.0):
            for kind, target in (("continuous", v), ("binary", w)):
                case("target", [-1.0 if sm == "auto" else sm], [cat, target, cq], lambda: pp.TargetEncoder(smooth=sm, target_type=kind).fit(cat, target).transform(cq))
        wide = np.vstack([x[:5], q, x.min(0), x.max(0)])
        for kn, deg, how, bias in ((5, 3, "uniform", True), (2, 1, "uniform", False), (4, 2, "quantile", True), (6, 4, "quantile", False)):
            case("spline", [kn, deg, how == "quantile", bias], [x, wide], lambda: pp.SplineTransformer(kn, deg, knots=how, include_bias=bias).fit(x).transform(wide))
        pos = np.round(np.abs(x), 1)
        pos[0, 0] = 0
        for st in (1, 2, 3):
            case("chi2_sampler", [st], [pos], lambda: ka.AdditiveChi2Sampler(sample_steps=st).fit_transform(pos))
        km = M.pairwise.rbf_kernel(x)
        case("kernel_center", [], [km], lambda: pp.KernelCenterer().fit_transform(km))
        # Factor models
        for nc in (1, 2):
            fa = decomposition.FactorAnalysis(nc, svd_method="lapack", tol=1e-4, max_iter=5000)
            case("factors", [nc, 1e-4], [c, c[:4]], lambda: (lambda e: (e.get_covariance(), e.noise_variance_, facing(e.components_.T).T, e.transform(c[:4]) * np.sign(e.components_[np.arange(nc), np.argmax(np.abs(e.components_), axis=1)]), e.loglike_[-1]))(fa.fit(c)), 1e-5)
            for bs in (d + 1, 10, n):
                case("incremental_pca", [nc, bs], [x, q], lambda: (lambda e: (e.mean_, facing(e.components_.T).T, e.explained_variance_, e.explained_variance_ratio_, e.singular_values_))(decomposition.IncrementalPCA(nc, batch_size=bs).fit(x)), 1e-6)
            case("pls_svd", [nc], [c, ys], lambda: cross_decomposition.PLSSVD(nc).fit_transform(c, ys), 1e-6)
        emp = np.cov(c.T, bias=True)
        for al in (0.05, 0.3, 2.0):
            def tied():
                try:
                    r = covariance.graphical_lasso(emp, al, tol=1e-9, enet_tol=1e-11, max_iter=2000)
                except FloatingPointError:  # Its solver gives up on some nearly dependent columns.
                    return None
                return np.linalg.inv(r[1]), (r[1] + r[1].T) / 2  # Its covariance is less exact than its inverse.
            case("graphical_lasso", [al], [emp], tied, 1e-5)
        for nn in (4, 7):
            near = ne.kneighbors_graph(x, nn).toarray()
            if np.sum(np.abs(np.linalg.eigvals(near / nn) - 1) < 1e-9) > 1:
                continue  # Several closed groups: any mix of their layouts is as good.
            case("lle", [nn, 2], [x], lambda: facing(manifold.LocallyLinearEmbedding(n_neighbors=nn, n_components=2, eigen_solver="dense").fit_transform(x)), 1e-4)
        # Clusters
        for da_, pref in ((0.5, None), (0.8, -30.0), (0.5, -5.0)):
            def heads():
                es = [AffinityPropagation(damping=da_, preference=pref, random_state=r).fit(x) for r in range(12)]
                if len({tuple(e.labels_) + tuple(e.cluster_centers_indices_) for e in es}) > 1:
                    return None  # It breaks ties with random noise.
                return np.asarray(es[0].cluster_centers_indices_).ravel(), es[0].labels_
            case("affinity", [da_, 1.0 if pref is None else pref], [x], heads)
        big, _ = blobs(60, 2, k, 0.6)
        for ms_, xi, size in ((5, 0.05, None), (3, 0.1, None), (4, 0.02, 8)):
            e = OPTICS(min_samples=ms_, xi=xi, min_cluster_size=size).fit(big)
            case("optics", [ms_, xi, size or -1, 1.0], [big], lambda: (e.ordering_, e.reachability_, e.core_distances_, e.predecessor_, e.labels_, cluster_optics_dbscan(reachability=e.reachability_, core_distances=e.core_distances_, ordering=e.ordering_, eps=1.0)))
        # Gaussian process, baselines, combinations
        for ga in (0.1, 0.5):
            e = gp.GaussianProcessClassifier(gp.kernels.RBF((1 / (2 * ga)) ** 0.5), optimizer=None).fit(x, y)
            for one in getattr(e.base_estimator_, "estimators_", [e.base_estimator_]):
                one.L_ = np.tril(one.L_)  # The upper half can hold leftovers, which would spoil the variance.
            case("gpc", [ga], [x, y, q], lambda: (e.predict_proba(q), e.predict(q)), 1e-6)
        for st in ("prior", "most_frequent", "uniform"):
            case("dummy", [st], [y], lambda: dummy.DummyClassifier(strategy=st).fit(x, y).predict_proba(x[:1]))
        for st, qu in (("mean", None), ("median", None), ("quantile", 0.3)):
            case("dummy_number", [st], [v], lambda: dummy.DummyRegressor(strategy=st, quantile=qu).fit(u, v).constant_)
        ridge = lambda: lm.RidgeClassifier(1.0)
        case("ovr", [], [x, y, q], lambda: multiclass.OneVsRestClassifier(ridge()).fit(x, y).predict(q))
        case("ovo", [], [x, y, q], lambda: multiclass.OneVsOneClassifier(ridge()).fit(x, y).predict(q))
        for keep, step in ((1, 1), (2, 2)):
            case("rfe", [keep, step], [c, v], lambda: fs.RFE(lm.LinearRegression(), n_features_to_select=keep, step=step).fit(c, v).ranking_)


def more_batch():
    from sklearn import multioutput
    for t in range(14):
        n, d, k = int(rng.integers(12, 40)), int(rng.integers(2, 6)), 2 + t % 3
        x, y = blobs(n, d, k, 2.0)
        y = np.array([-2, 0, 5, 9])[y]
        g = np.where(rng.random(n) < 0.6, y, np.array([-2, 0, 5, 9])[rng.integers(0, k, n)])
        u, v = line(n, d)
        q = rng.normal(0, 3, (6, d))
        # classification_report
        def rep():
            r = M.classification_report(y, g, output_dict=True, zero_division=0)
            out = []
            for lbl in sorted(set(y.tolist()) | set(g.tolist())):
                e = r[str(lbl)]
                out += [e["precision"], e["recall"], e["f1-score"], e["support"]]
            out += [r["accuracy"]]
            for avg in ("macro avg", "weighted avg"):
                e = r[avg]
                out += [e["precision"], e["recall"], e["f1-score"], e["support"]]
            return out
        case("class_report", [], [y, g], rep)
        # consensus_score (square and rectangular)
        ka, kb = 2 + t % 3, 2 + (t + 1) % 3
        ar = (rng.random((ka, n)) < 0.4).astype(float)
        ac = (rng.random((ka, d + 2)) < 0.5).astype(float)
        br = (rng.random((kb, n)) < 0.4).astype(float)
        bc = (rng.random((kb, d + 2)) < 0.5).astype(float)
        case("consensus", [], [ar, ac, br, bc], lambda: M.consensus_score((ar, ac), (br, bc)), 1e-8)
        # RidgeClassifierCV
        for fi in (0, 1):
            def rccv():
                m = lm.RidgeClassifierCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0), fit_intercept=bool(fi)).fit(x, y)
                return np.atleast_2d(m.coef_), m.intercept_ + np.zeros(1 if k == 2 else k), m.predict(q), m.alpha_
            case("ridge_class_cv", [fi], [x, y, q], rccv, 1e-7)
        # MultiOutputRegressor & MultiOutputClassifier & RegressorChain
        ys = np.column_stack([v, u @ rng.normal(0, 1, d) + rng.normal(0, 1, n)])
        case("multi_reg", [], [u, ys, q], lambda: multioutput.MultiOutputRegressor(lm.Ridge(alpha=1.0)).fit(u, ys).predict(q), 1e-8)
        case("reg_chain", [], [u, ys, q], lambda: multioutput.RegressorChain(lm.Ridge(alpha=1.0)).fit(u, ys).predict(q), 1e-8)
        yc = np.column_stack([y, (rng.random(n) < 0.5).astype(int)])
        case("multi_clf", [], [x, yc, q], lambda: multioutput.MultiOutputClassifier(lm.RidgeClassifier(alpha=1.0)).fit(x, yc).predict(q), 1e-8)
        # SelectPercentile
        sc = rng.normal(0, 5, d + 4)
        sc[0] = np.nan if t % 5 == 0 else sc[0]
        if not np.isnan(sc).any():
            for pct in (10, 25, 50, 75, 100):
                case("select_pct", [pct], [sc], lambda: np.flatnonzero(fs.SelectPercentile(lambda X, y: (sc, sc), percentile=pct).fit(np.zeros((3, len(sc))), [0, 1, 1]).get_support()))
        # SelectFromModel (explicit threshold and mean)
        imp = rng.normal(0, 2, d + 3)
        case("select_model", [-1.0], [imp], lambda: np.flatnonzero(np.abs(imp) >= np.mean(np.abs(imp))))
        case("select_model", [1.0], [imp], lambda: np.flatnonzero(np.abs(imp) >= 1.0))
    # NuSVR (checked against sklearn 1.10.0)
    for t in range(10):
        n, d = int(rng.integers(12, 30)), int(rng.integers(2, 5))
        u, v = line(n, d)
        q = rng.normal(0, 2, (5, d))
        for nu in (0.3, 0.7):
            case("nusvr", [nu, 2.0, 0.2], [u, v, q], lambda: svm.NuSVR(nu=nu, C=2.0, kernel="rbf", gamma=0.2, tol=1e-6).fit(u, v).predict(q), 1e-3)
    # NuSVC (checked against sklearn 1.10.0)
    for t in range(10):
        n, d, k = int(rng.integers(14, 30)), int(rng.integers(2, 4)), 2 + t % 2
        x, y = blobs(n, d, k, 1.5)
        q = rng.normal(0, 2, (5, d))
        case("nusvc", [0.4, 0.2], [x, y, q], lambda: svm.NuSVC(nu=0.4, kernel="rbf", gamma=0.2, tol=1e-6).fit(x, y).predict(q), 1e-4)
    # TfidfVectorizer (checked against sklearn 1.10.0)
    vocab_words = ["the", "cat", "sat", "on", "mat", "Dog", "dog", "bird", "runs", "fast"]
    for t in range(12):
        docs = [" ".join(rng.choice(vocab_words, int(rng.integers(2, 7)))) for _ in range(int(rng.integers(2, 6)))]
        text = "~".join(docs)
        for lo, hi in ((1, 1), (1, 2)):
            for norm in ("l1", "l2"):
                case("tfidf_vec", [1, lo, hi, norm, 1, 1, 0, text], [], lambda: fe.text.TfidfVectorizer(lowercase=True, ngram_range=(lo, hi), norm=norm, use_idf=True, smooth_idf=True, sublinear_tf=False).fit_transform(docs).toarray(), 1e-9)
    # QuantileRegressor (alpha=0 exact pinball loss, checked against sklearn 1.10.0 HiGHS)
    for t in range(10):
        n, d = int(rng.integers(20, 40)), int(rng.integers(2, 4))
        u, v = line(n, d)
        q = rng.normal(0, 2, (5, d))
        for tau in (0.25, 0.5, 0.75):
            def qreg():
                m = lm.QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit(u, v)
                return M.mean_pinball_loss(v, m.predict(u), alpha=tau)
            case("quantile_reg", [tau], [u, v, q], qreg, 1e-4)
    # FeatureAgglomeration (mean of Ward-clustered columns, sorted per-row for cluster label invariance)
    for t in range(10):
        n, d = int(rng.integers(12, 24)), int(rng.integers(4, 7))
        x = rng.normal(0, 2, (n, d))
        q = rng.normal(0, 2, (4, d))
        for nc in (2, 3):
            case("feat_agglo", [nc], [x, q], lambda: np.sort(cluster.FeatureAgglomeration(n_clusters=nc).fit(x).transform(q), axis=1), 1e-8)


for part in (preprocessing, linear, metrics, selection, neighbours, trees, kernels, clusters, words, more, extras, more_batch):
    part()
print("\n".join(OUT))
