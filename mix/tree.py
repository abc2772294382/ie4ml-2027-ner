"""Fixed numeric CPU classifier for the existing semantic reranker features."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from scipy.special import expit

CONFIG = dict(loss='auto', max_depth=3, max_leaf_nodes=8, min_samples_leaf=128,
              learning_rate=.065, max_iter=100, l2_regularization=5., max_bins=255,
              early_stopping=False, random_state=45)
THRESHOLD = .38
WIDTH = 27


def matrix(x):
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != WIDTH or x.dtype.kind != 'f':
        raise ValueError('Expected a numeric 27-column matrix')
    if not np.isfinite(x).all() or not np.all(x[:,0] == 1):
        raise ValueError('Nonfinite evidence or wrong intercept')
    return np.ascontiguousarray(x, dtype=np.float64)


def train(x, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    x = matrix(x)
    y = np.asarray(y)
    if y.shape != (len(x),) or set(np.unique(y)) != {0,1}:
        raise ValueError('Expected one binary target per row and both classes')
    model = HistGradientBoostingClassifier(**CONFIG).fit(x, y)
    if model.n_iter_ != 100 or model.do_early_stopping_ or model.classes_.tolist() != [0,1]:
        raise ValueError('Unexpected stopping or labels')
    return model


def export(model):
    """Numeric, non-categorical trees only. The reader needs NumPy and SciPy."""
    trees = []
    for stage in model._predictors:
        if len(stage) != 1:
            raise ValueError('Only binary scores are supported')
        nodes = stage[0].nodes
        if (nodes['is_categorical'].any() or nodes['depth'].max() > CONFIG['max_depth']
                or nodes['is_leaf'].sum() > CONFIG['max_leaf_nodes']):
            raise ValueError('Unexpected tree layout')
        table = []
        for i, n in enumerate(nodes):
            if n['is_leaf']:
                if n['count'] < CONFIG['min_samples_leaf']:
                    raise ValueError('Unexpected leaf size')
                table.append([-1, float(n['value']), i, i])
            else:
                table.append([int(n['feature_idx']), float(n['num_threshold']), int(n['left']), int(n['right'])])
        trees.append(table)
    return dict(config=CONFIG, intercept=float(np.ravel(model._baseline_prediction)[0]), trees=trees)


def replay(model, x):
    """Apply splits in original order, including equality on the left branch."""
    values = matrix(x)
    if model['config'] != CONFIG or len(model['trees']) != CONFIG['max_iter']:
        raise ValueError('Unexpected training protocol')
    total = np.full(len(values), model['intercept'], dtype=np.float64)
    rows = np.arange(len(values))
    for table in model['trees']:
        t = np.asarray(table, np.float64)
        if t.ndim != 2 or t.shape[1] != 4 or not 1 <= len(t) <= 15 or not np.isfinite(t).all():
            raise ValueError('Invalid numeric tree')
        selector = t[:,0].astype(int)
        children = t[:,2:].astype(int)
        if not np.all((-1<=selector) & (selector<WIDTH)) or not np.all((0<=children) & (children<len(t))):
            raise ValueError('Out-of-range node')
        pos = np.zeros(len(values), np.intp)
        for _ in range(CONFIG['max_depth']):
            feature = selector[pos]
            right = values[rows, np.maximum(feature,0)] > t[pos,1]
            pos = np.where(feature == -1, pos, children[pos, right.astype(int)])
        if (selector[pos] != -1).any():
            raise ValueError('Tree exceeds the allowed depth')
        total += t[pos,1]
    if not np.isfinite(total).all():
        raise ValueError('Invalid probability scores')
    return expit(total)


def checked(x, model, reference):
    p = replay(model, x)
    if not np.allclose(p, reference, rtol=0., atol=2.e-15) or not np.array_equal(p >= THRESHOLD, reference >= THRESHOLD):
        raise ValueError('Portable replay differs from the fitted classifier')
    return float(np.max(np.abs(p-reference), initial=0))


def combine(soft, tree):
    if soft.shape != tree.shape or soft.ndim != 1:
        raise ValueError('Mismatched probability vectors')
    if not all(np.all((v>=0) & (v<=1)) for v in (soft, tree)):
        raise ValueError('Invalid probabilities')
    return (soft + tree) / 2.


def assign(holdouts, fold):
    """Return the other folds in ascending order, or all four for the final fit."""
    if len(holdouts) != 4 or fold not in range(5) or any(len(xs)!=20 for xs in holdouts):
        raise ValueError('Expected four 20-paper groups')
    if len(set().union(*map(set, holdouts))) != 80:
        raise ValueError('Duplicate paper across fold assignments')
    return [i for i in range(4) if fold!=i]

