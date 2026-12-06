"""Supporting algorithm 1: PSO-based binary feature selection (Tutorial 5) using
thresholded continuous positions (cf. binary PSO, Kennedy & Eberhart 1997).

Each particle is a real vector x (one entry per feature). Feature j is selected
when sigmoid(x_j) > 0.5. Velocity/position updates are exactly Tutorial 5's:
    v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x);  x = clip(x + v)
Fitness = speaker-grouped cross-validated balanced accuracy of a small neural
network, minus a penalty per selected feature (fewer features = less overfitting).
"""
import numpy as np
import warnings
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score
from .model import ControlScaler


def speaker_folds(y, groups, n_folds=5, seed=42):
    """Split SPEAKERS (not recordings) into folds, dealing patients and healthy speakers
    round-robin so every fold has both classes. Plain numpy, so the folds are identical on
    every computer and library version."""
    rng = np.random.default_rng(seed)
    spk_label = {g: int(l) for g, l in zip(groups, y)}
    fold_of = {}
    for lab in (0, 1):
        spks = sorted(g for g, l in spk_label.items() if l == lab)
        for i, g in enumerate(rng.permutation(spks)):
            fold_of[g] = i % n_folds
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n_folds)]


class FeatureSelectionPSO:
    def __init__(self, X, y, groups, n_particles=20, iters=30, w=0.5, c1=1.5, c2=1.5,
                 lam=0.05, n_folds=5, min_features=3, bound=4.0, seed=42):
        self.y, self.groups = np.asarray(y), np.asarray(groups)
        self.d = X.shape[1]
        self.n_particles, self.iters = n_particles, iters
        self.w, self.c1, self.c2, self.lam = w, c1, c2, lam
        self.min_features, self.bound = min_features, bound
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        # scale each fold once (column-wise scaling, so subsetting columns later is valid)
        n_folds = min(n_folds, len(np.unique(self.groups)))
        self.folds = []
        for tr, te in speaker_folds(self.y, self.groups, n_folds, seed):
            sc = ControlScaler().fit(X[tr], self.y[tr])
            self.folds.append((sc.transform(X[tr]), self.y[tr], sc.transform(X[te]), self.y[te]))

    def mask(self, x):
        m = 1 / (1 + np.exp(-x)) > 0.5
        if m.sum() < self.min_features:  # always keep a few features
            m[np.argsort(-x)[:self.min_features]] = True
        return m

    def fitness(self, m):
        key = m.tobytes()
        if key in self.cache:
            return self.cache[key]
        scores = []
        for Xtr, ytr, Xte, yte in self.folds:
            clf = MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-3, max_iter=300,
                                early_stopping=True, random_state=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(Xtr[:, m], ytr)
                scores.append(balanced_accuracy_score(yte, clf.predict(Xte[:, m])))
        acc = float(np.mean(scores))
        f = acc - self.lam * m.sum() / self.d
        self.cache[key] = (f, acc)
        return f, acc

    def run(self, verbose=True):
        P, d, b = self.n_particles, self.d, self.bound
        x = self.rng.uniform(-b, b, (P, d))
        v = np.zeros((P, d))  # zero initial velocity, as in Tutorial 5
        fit = np.array([self.fitness(self.mask(xi))[0] for xi in x])
        pbest, pbest_fit = x.copy(), fit.copy()
        g = int(np.argmax(fit))
        gbest, gbest_fit = x[g].copy(), fit[g]
        self.history = [dict(iter=0, best=gbest_fit, mean=fit.mean(),
                             n_selected=int(self.mask(gbest).sum()))]
        for t in range(1, self.iters + 1):
            r1, r2 = self.rng.random((P, d)), self.rng.random((P, d))
            v = self.w * v + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (gbest - x)
            v = np.clip(v, -b, b)
            x = np.clip(x + v, -b, b)
            fit = np.array([self.fitness(self.mask(xi))[0] for xi in x])
            better = fit > pbest_fit
            pbest[better], pbest_fit[better] = x[better], fit[better]
            g = int(np.argmax(pbest_fit))
            if pbest_fit[g] > gbest_fit:
                gbest, gbest_fit = pbest[g].copy(), pbest_fit[g]
            self.history.append(dict(iter=t, best=gbest_fit, mean=fit.mean(),
                                     n_selected=int(self.mask(gbest).sum())))
            if verbose and (t % 5 == 0 or t == 1):
                print(f"iter {t:3d}  best fitness {gbest_fit:.3f}  "
                      f"features {self.mask(gbest).sum()}/{d}")
        self.best_mask = self.mask(gbest)
        self.best_fitness, self.best_cv_acc = self.fitness(self.best_mask)
        return self.best_mask


def _pso_without(args):
    X, y, groups, spk, kw = args
    tr = groups != spk
    pso = FeatureSelectionPSO(X[tr], y[tr], groups[tr], **kw)
    return spk, [int(i) for i in np.where(pso.run(verbose=False))[0]], float(pso.best_cv_acc)


def nested_pso(X, y, groups, n_jobs=2, **pso_kw):
    """Nested feature selection for an honest leave-one-speaker-out test.
    For every speaker, PSO is run on the OTHER speakers only, so the features used to
    test a speaker were chosen without ever seeing that speaker.
    Returns {speaker: dict(features=[column indices], cv_acc=inner CV accuracy)}."""
    X, y, groups = np.asarray(X, float), np.asarray(y), np.asarray(groups)
    jobs = [(X, y, groups, s, pso_kw) for s in sorted(np.unique(groups))]
    if n_jobs > 1:
        from multiprocessing import Pool
        with Pool(n_jobs) as pool:
            res = pool.map(_pso_without, jobs)
    else:
        res = []
        for j in jobs:
            res.append(_pso_without(j))
            print(f"  without {j[3]}: {len(res[-1][1])} features")
    return {s: dict(features=f, cv_acc=a) for s, f, a in res}
