"""Lists which public names of NumPy, pandas, scikit-learn and PyTorch have a counterpart here.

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
import torch
import torch.nn.functional
from sklearn.utils import all_estimators

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).parent.parent


def ours(folder):
    text = "\n".join(p.read_text() for p in (ROOT / folder).glob("*.blood") if "tests" not in p.name)
    names = re.findall(r"pub (?:fn|struct|enum) (?:\w+\.)?(\w+)", text) + [n for n in re.findall(r"`(\w+)`", "\n".join(re.findall(r"///.*", text))) if n.lower() not in NOT_NAMES]
    # Variants of an enum, such as the methods of an optimizer.
    for body in re.findall(r"pub enum \w+ \{(.*?)\n\}|pub enum \w+ \{([^\n]*)\}", text, flags=re.S):
        names += re.findall(r"\b([A-Z]\w+)", "".join(body))
    names += [re.sub(r"^(str|dt|text|time)_", "", n) for n in names]
    return {n.lower().replace("_", "") for n in names}


# Words in comments that are arguments or descriptions, not ports of the function of that name.
NOT_NAMES = {"at", "keys", "loc", "name", "real", "dim", "index", "inner", "mode", "negative", "positive", "size", "to"}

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
    # Losses are functions of the graph, containers are lists or structs.
    "bceloss": "binarycrossentropy", "bcewithlogitsloss": "binarycrossentropywithlogits", "crossentropyloss": "crossentropy", "kldivloss": "kldiv", "modulelist": "sequential",
    "circularpad": "pad", "constantpad": "pad", "reflectionpad": "pad", "replicationpad": "pad", "zeropad": "pad", "upsample": "interpolate", "upsamplingbilinear": "interpolate", "upsamplingnearest": "interpolate",
    # Schedules are variants of one enum.
    "steplr": "step", "multisteplr": "multistep", "constantlr": "constant", "linearlr": "linear", "exponentiallr": "exponential", "polynomiallr": "polynomial", "cosineannealinglr": "cosineannealing",
    "cosineannealingwarmrestarts": "cosinewarmrestarts", "onecyclelr": "onecycle", "cycliclr": "cyclic", "sequentiallr": "sequence", "chainedscheduler": "chained",
    # PyTorch spells these in more than one way.
    "absolute": "abs", "arccos": "acos", "arccosh": "acosh", "arcsin": "asin", "arcsinh": "asinh", "arctan": "atan", "arctan2": "atan2", "arctanh": "atanh", "clip": "clamp", "clampmin": "clamp", "clampmax": "clamp",
    "greater": "gt", "greaterequal": "ge", "less": "lt", "lessequal": "le", "notequal": "ne", "negative": "neg", "fix": "trunc", "mm": "matmul", "mv": "matmul", "ger": "outer", "broadcastto": "expand", "expandas": "expand",
    "moveaxis": "movedim", "swapaxes": "transpose", "swapdims": "transpose", "viewas": "reshape", "reshapeas": "reshape", "view": "reshape", "ravel": "flatten", "nelement": "numel", "msort": "sort",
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


def classes(m, base):
    return sorted(n for n in dir(m) if not n.startswith("_") and inspect.isclass(getattr(m, n)) and issubclass(getattr(m, n), base) and getattr(m, n) is not base)


def without_rank(names):
    """`Conv1d`, `Conv2d` and `Conv3d` are one layer here; `relu_` is `relu` in place."""
    return sorted({re.sub(r"([1-3]d)?(_with_indices)?_?$", "", n) for n in names})


torch_ = ours("blood-torch")
report("torch.nn layers", without_rank(classes(torch.nn, torch.nn.Module)), torch_)
report("torch.nn.functional", without_rank(n for n in functions(torch.nn.functional) if not n.startswith(("has_", "handle_", "boolean_"))), torch_)
report("torch.optim", classes(torch.optim, torch.optim.Optimizer), torch_)
report("torch.optim.lr_scheduler", classes(torch.optim.lr_scheduler, torch.optim.lr_scheduler.LRScheduler), torch_)
report("torch.nn.init", without_rank(n for n in functions(torch.nn.init) if n.endswith("_")), torch_)
report("torch.Tensor", without_rank(n for n in dir(torch.Tensor) if not n.startswith("_") and callable(getattr(torch.Tensor, n))), torch_)
