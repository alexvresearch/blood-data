"""Lists which public names of NumPy, pandas and scikit-learn have a counterpart here.

Usage: coverage.py [missing]. Counts names only: options can still be missing.
"""
import inspect
import pathlib
import re
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.utils import all_estimators

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).parent.parent


def ours(folder):
    text = "\n".join(p.read_text() for p in (ROOT / folder).glob("*.blood") if "tests" not in p.name)
    names = re.findall(r"pub (?:fn|struct|enum) (?:\w+\.)?(\w+)", text) + re.findall(r"`(\w+)`", "\n".join(re.findall(r"///.*", text)))
    return {n.lower().replace("_", "") for n in names}


# Same thing under another name.
ALIAS = {
    "minmaxscaler": "minmaxscaler", "onehotencoder": "onehotencoder", "simpleimputer": "fitimputer", "knnimputer": "knnimpute", "maxabsscaler": "maxabsscaler",
    "powertransformer": "fitpower", "normalizer": "normalize", "binarizer": "binarize", "lineardiscriminantanalysis": "fitlda", "quadraticdiscriminantanalysis": "fitqda",
    "nearestcentroid": "fitnearestcentroid", "localoutlierfactor": "localoutlierfactor", "kerneldensity": "kerneldensity", "kernelpca": "kernelpca", "truncatedsvd": "truncatedsvd",
    "nmf": "nmf", "fastica": "fastica", "plsregression": "fitpls", "extratreesclassifier": "extratreesclassifier", "mlpclassifier": "fitclassifier", "mlpregressor": "fitregressor",
    "radiusneighborsclassifier": "classify", "radiusneighborsregressor": "regress", "variancethreshold": "variancethreshold", "gridsearchcv": "gridsearch", "labelspreading": "labelspreading",
    "elasticnetcv": "lassocv", "selectfpr": "selectfpr", "nearestneighbors": "nearestneighbors", "classicalmds": "classicalmds", "spectralembedding": "spectralembedding",
    "isomap": "isomap", "orthogonalmatchingpursuit": "orthogonalmatchingpursuit", "categoricalnb": "fitcategoricalnb",
    "precisionrecallfscoresupport": "precisionrecallfscore", "coverageerror": "labelranking", "labelrankingloss": "labelranking", "labelrankingaverageprecisionscore": "labelranking",
    "pairwisekernels": "kernelmatrix", "euclideandistances": "pairwisedistances", "computeclassweight": "balancedclassweights", "rregression": "rregression",
    "tweedieregressor": "tweedieregressor", "empiricalcovariance": "empiricalcovariance",
}


def report(title, names, have):
    done = [n for n in names if (k := n.lower().replace("_", "")) in have or ALIAS.get(k) in have]
    print(f"{title}: {len(done)} of {len(names)}")
    if len(sys.argv) > 1:
        print("  missing:", " ".join(n for n in names if n not in done))


def functions(m):
    return sorted(n for n in dir(m) if not n.startswith("_") and callable(getattr(m, n)) and not inspect.isclass(getattr(m, n)))


def methods(c):
    return sorted(n for n in dir(c) if not n.startswith("_"))


nd, df, learn = ours("blood-array"), ours("blood-frame"), ours("blood-learn")
report("numpy functions", functions(np), nd)
report("numpy.linalg", functions(np.linalg), nd)
report("pandas.DataFrame", methods(pd.DataFrame), df)
report("pandas.Series", methods(pd.Series), df)
report("pandas.Series.str", methods(pd.Series.str), df)
report("pandas.Series.dt", methods(pd.Series(pd.to_datetime(["2020"])).dt), df)
report("sklearn estimators", [n for n, _ in all_estimators()], learn)
import sklearn.metrics
report("sklearn.metrics", functions(sklearn.metrics), learn)
