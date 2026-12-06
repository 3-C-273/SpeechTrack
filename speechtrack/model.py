"""Main algorithm: a multilayer perceptron (Tutorial 1) evaluated with
leave-one-speaker-out (LOSO) cross-validation."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score


class ControlScaler:
    """Impute with medians, then z-score against the HEALTHY speakers of the
    training data: each feature becomes "how far from typical healthy speech".
    Fitted on training folds only, so no information leaks from the test speaker."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.median_ = np.nanmedian(X, axis=0)
        self.median_ = np.where(np.isfinite(self.median_), self.median_, 0.0)
        Xi = np.where(np.isfinite(X), X, self.median_)
        ref = Xi[np.asarray(y) == 0] if (np.asarray(y) == 0).sum() >= 5 else Xi
        self.mu_ = ref.mean(axis=0)
        self.sd_ = ref.std(axis=0) + 1e-6
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        Xi = np.where(np.isfinite(X), X, self.median_)
        return np.clip((Xi - self.mu_) / self.sd_, -8, 8).astype(np.float32)

    def state(self):
        return dict(median=self.median_.tolist(), mu=self.mu_.tolist(), sd=self.sd_.tolist())

    @classmethod
    def from_state(cls, s):
        o = cls()
        o.median_, o.mu_, o.sd_ = (np.array(s[k]) for k in ("median", "mu", "sd"))
        return o


class MLP(nn.Module):
    def __init__(self, d_in, hidden=(8,), dropout=0.5):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X, y, hidden=(8,), dropout=0.5, epochs=60, lr=1e-3, batch=64,
              weight_decay=1e-4, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(np.asarray(y), dtype=torch.float32)
    model = MLP(X.shape[1], hidden, dropout)
    pos = y.sum().item()
    pos_weight = torch.tensor((len(y) - pos) / max(pos, 1.0))  # balance classes
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(y)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def metrics(y_true, prob, thr=0.5):
    y_true = np.asarray(y_true)
    pred = (np.asarray(prob) >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum()); tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum()); fn = int(((pred == 0) & (y_true == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    out = dict(accuracy=(tp + tn) / max(len(y_true), 1), sensitivity=sens, specificity=spec,
               balanced_accuracy=(sens + spec) / 2, f1=f1_score(y_true, pred, zero_division=0),
               tp=tp, tn=tn, fp=fp, fn=fn)
    try:
        out["auc"] = roc_auc_score(y_true, prob)
    except ValueError:
        out["auc"] = float("nan")
    return out


def train_logreg(X, y, C=0.1):
    """Baseline: L2-regularised logistic regression (a linear model, no hidden layer)."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, y)


def loso_evaluate(X, y, speakers, feat_idx=None, fold_features=None, verbose=False, model="nn", **mlp_kw):
    """Leave-one-speaker-out: every speaker is tested by a model that never heard them.
    model="nn" trains the MLP (main algorithm); model="lr" trains the logistic-regression baseline.
    fold_features: optional {test speaker: list of column indices}, e.g. the features PSO chose
    WITHOUT that speaker (nested PSO), so feature selection never sees the test speaker either.

    Returns (per-recording probabilities, recording-level metrics,
             speaker-level table, speaker-level metrics)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    speakers = np.asarray(speakers)
    if feat_idx is not None:
        X = X[:, feat_idx]
    prob = np.zeros(len(y), dtype=np.float64)
    X_full = X
    for spk in np.unique(speakers):
        te = speakers == spk
        tr = ~te
        X = X_full[:, fold_features[spk]] if fold_features is not None else X_full
        sc = ControlScaler().fit(X[tr], y[tr])
        if model == "lr":
            clf = train_logreg(sc.transform(X[tr]), y[tr])
            prob[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        else:
            net = train_mlp(sc.transform(X[tr]), y[tr], **mlp_kw)
            prob[te] = predict_proba(net, sc.transform(X[te]))
        if verbose:
            print(f"  {spk}: mean p = {prob[te].mean():.2f} (true label {y[te][0]})")
    rec = metrics(y, prob)
    import pandas as pd
    spk_tab = (pd.DataFrame(dict(speaker=speakers, label=y, prob=prob))
                 .groupby("speaker").agg(label=("label", "first"), mean_prob=("prob", "mean"),
                                         n=("prob", "size")).reset_index())
    spk_m = metrics(spk_tab.label.values, spk_tab.mean_prob.values)
    return prob, rec, spk_tab, spk_m


def estimate_mdc(severity, speakers, k=3, n_draws=300, seed=0):
    """Minimal detectable change (MDC95) of a k-recording session average.

    Within one speaker the true severity does not change between recordings, so the
    difference between the means of two random, non-overlapping sets of k recordings
    is pure measurement noise (split-half test-retest).
        SEM   = SD(difference) / sqrt(2)
        MDC95 = 1.96 * sqrt(2) * SEM
    A change smaller than MDC95 cannot be told apart from day-to-day noise."""
    rng = np.random.default_rng(seed)
    severity, speakers = np.asarray(severity, float), np.asarray(speakers)
    diffs = []
    for s in np.unique(speakers):
        v = severity[speakers == s]
        v = v[np.isfinite(v)]
        if len(v) < 2 * k:
            continue
        for _ in range(n_draws):
            idx = rng.permutation(len(v))[:2 * k]
            diffs.append(v[idx[:k]].mean() - v[idx[k:]].mean())
    sd_diff = float(np.std(diffs))
    sem = sd_diff / np.sqrt(2)
    return dict(k=k, sem=sem, mdc95=1.96 * np.sqrt(2) * sem, n_pairs=len(diffs))
