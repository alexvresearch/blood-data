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
import sklearn.metrics
from sklearn.utils import all_estimators

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).parent.parent


def ours(folder):
    text = "\n".join(p.read_text() for p in (ROOT / folder).glob("*.blood") if "tests" not in p.name)
    names = re.findall(r"pub (?:fn|struct|enum) (?:\w+\.)?(\w+)", text) + re.findall(r"`(\w+)`", "\n".join(re.findall(r"///.*", text)))
    names += [re.sub(r"^(str|dt|text|time)_", "", n) for n in names]
    return {n.lower().replace("_", "") for n in names}


# Same thing under another name.
ALIAS = {
    # pandas spells these in more than one way.
    "truediv": "div", "divide": "div", "subtract": "sub", "multiply": "mul", "radd": "add", "rsub": "sub", "rmul": "mul", "rdiv": "div", "rtruediv": "div",
    "rfloordiv": "floordiv", "rmod": "mod", "rpow": "pow", "rdivmod": "divmod", "isnull": "isna", "notnull": "notna", "kurtosis": "kurt", "product": "prod", "agg": "agg",
    "argmin": "idxmin", "argmax": "idxmax", "weekday": "dayofweek", "daysinmonth": "daysinmonth", "assign": "with", "join": "merge", "t": "transpose", "map": "map",
    "simpleimputer": "fitimputer", "knnimputer": "knnimpute", 
    "powertransformer": "fitpower", "normalizer": "normalize", "binarizer": "binarize", "lineardiscriminantanalysis": "fitlda", "quadraticdiscriminantanalysis": "fitqda",
    "nearestcentroid": "fitnearestcentroid", 
    "plsregression": "fitpls", "mlpclassifier": "fitclassifier", "mlpregressor": "fitregressor",
    "radiusneighborsclassifier": "classify", "radiusneighborsregressor": "regress", "gridsearchcv": "gridsearch", 
    "elasticnetcv": "lassocv", 
    "categoricalnb": "fitcategoricalnb",
    "precisionrecallfscoresupport": "precisionrecallfscore", "coverageerror": "labelranking", "labelrankingloss": "labelranking", "labelrankingaverageprecisionscore": "labelranking",
    "pairwisekernels": "kernelmatrix", "euclideandistances": "pairwisedistances", "computeclassweight": "balancedclassweights", 
    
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


arr, df, learn = ours("blood-array"), ours("blood-frame"), ours("blood-learn")
report("numpy functions", functions(np), arr)
report("numpy.linalg", functions(np.linalg), arr)
report("pandas.DataFrame", methods(pd.DataFrame), df)
report("pandas.Series", methods(pd.Series), df)
report("pandas.Series.str", methods(pd.Series.str), df)
report("pandas.Series.dt", methods(pd.Series(pd.to_datetime(["2020"])).dt), df)
report("sklearn estimators", [n for n, _ in all_estimators()], learn)
report("sklearn.metrics", functions(sklearn.metrics), learn)
