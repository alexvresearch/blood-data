"""Times scikit-learn on data it also writes for `bench models DIR`. Usage: sklearn_bench.py DIR"""
import sys
import time
import warnings
import numpy as np
from sklearn import cluster, decomposition, ensemble, linear_model as lm, metrics, mixture, naive_bayes, neighbors, preprocessing, svm, tree
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1)
N, D = 20000, 20
c = rng.normal(0, 1.2, (4, D))
y = rng.integers(0, 4, N)
x = c[y] + rng.normal(0, 2, (N, D))
t = x @ rng.normal(0, 1, D) + np.sin(x[:, 0]) * 3 + rng.normal(0, 1, N)
np.savetxt(sys.argv[1] + "/x.csv", np.c_[x, y, t], delimiter=",", fmt="%.17g", comments="", header=",".join([f"c{i}" for i in range(D)] + ["y", "t"]))
b = (y > 1).astype(int)
sx, sy, sb, st, q = x[:2000], y[:2000], b[:2000], t[:2000], x[-2000:]

CASES = {
    "StandardScaler": lambda: preprocessing.StandardScaler().fit_transform(x)[5, 1],
    "LinearRegression": lambda: lm.LinearRegression().fit(x, t).coef_[0],
    "Ridge": lambda: lm.Ridge().fit(x, t).coef_[0],
    "Lasso": lambda: lm.Lasso(alpha=0.1).fit(x, t).coef_[0],
    "LogisticRegression, 2 classes": lambda: lm.LogisticRegression().fit(x, b).coef_[0, 0],
    "LogisticRegression, 4 classes": lambda: lm.LogisticRegression().fit(x, y).coef_[0, 0],
    "GaussianNB": lambda: naive_bayes.GaussianNB().fit(x, y).predict(x).sum(),
    "LinearDiscriminantAnalysis": lambda: LinearDiscriminantAnalysis().fit(x, y).predict(x).sum(),
    "KNeighborsClassifier, 2000 rows": lambda: neighbors.KNeighborsClassifier(5).fit(x, y).predict(q).sum(),
    "DecisionTreeClassifier": lambda: tree.DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=0).fit(x, y).predict(x).sum(),
    "DecisionTreeRegressor": lambda: tree.DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=0).fit(x, t).predict(x).sum(),
    "RandomForestClassifier, 20 trees": lambda: (ensemble.RandomForestClassifier(20, random_state=0, n_jobs=1).fit(x, y).predict(q) == y[-2000:]).mean(),
    "GradientBoostingRegressor, 20 trees": lambda: ensemble.GradientBoostingRegressor(n_estimators=20).fit(x, t).predict(q).sum(),
    "SVC, 2000 rows": lambda: svm.SVC().fit(sx, sb).predict(q).sum(),
    "SVR, 2000 rows": lambda: svm.SVR().fit(sx, st).predict(q).sum(),
    "KMeans, 4 clusters": lambda: cluster.KMeans(4, init=x[:4], n_init=1).fit(x).inertia_,
    "DBSCAN, 2000 rows": lambda: cluster.DBSCAN(eps=7.0).fit(sx).labels_.sum(),
    "AgglomerativeClustering, 2000 rows": lambda: np.bincount(cluster.AgglomerativeClustering(4).fit(sx).labels_).max(),
    "GaussianMixture, 4 components": lambda: mixture.GaussianMixture(4, means_init=x[:4], random_state=0, max_iter=10).fit(x).weights_.max(),
    "PCA": lambda: decomposition.PCA(5).fit(x).explained_variance_[0],
    "roc_auc_score": lambda: metrics.roc_auc_score(b, x[:, 0]),
    "silhouette_score, 2000 rows": lambda: metrics.silhouette_score(sx, sy),
}
for name, go in CASES.items():
    times = []
    for _ in range(7):
        a = time.perf_counter()
        r = go()
        times.append(time.perf_counter() - a)
        if sum(times) > 2 and len(times) >= 3:
            break
    print(f"{name}\t{sorted(times)[len(times) // 2] * 1000:.2f}\t{float(r):.6g}", flush=True)
