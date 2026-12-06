"""End-to-end SpeechTrack pipeline: audio -> features -> PSO-selected NN -> fuzzy severity."""
import json
import numpy as np
import torch
from .features import extract_features, FEATURE_NAMES
from .model import ControlScaler, MLP, train_mlp, predict_proba
from .fuzzy import SeveritySystem, clinical_indices, severity_band


class SpeechTrack:
    def __init__(self, selected=None, hidden=(8,), dropout=0.5, mdc=10.0):
        self.mdc = float(mdc)   # minimal detectable change of the 0-100 score (set from data)
        self.selected = list(selected) if selected is not None else list(FEATURE_NAMES)
        self.hidden, self.dropout = tuple(hidden), dropout
        self.severity_fis = SeveritySystem()

    # ---------- training ----------
    def fit(self, X_all, y, **mlp_kw):
        """X_all: array with columns in FEATURE_NAMES order."""
        X_all = np.asarray(X_all, dtype=np.float64)
        self.full_scaler = ControlScaler().fit(X_all, y)        # for interpretable indices
        idx = [FEATURE_NAMES.index(f) for f in self.selected]
        self.scaler = ControlScaler().fit(X_all[:, idx], y)
        self.model = train_mlp(self.scaler.transform(X_all[:, idx]), y,
                               hidden=self.hidden, dropout=self.dropout, **mlp_kw)
        return self

    # ---------- inference ----------
    def assess_features(self, feats: dict):
        x_all = np.array([[feats.get(f, np.nan) for f in FEATURE_NAMES]], dtype=np.float64)
        idx = [FEATURE_NAMES.index(f) for f in self.selected]
        p = float(predict_proba(self.model, self.scaler.transform(x_all[:, idx]))[0])
        z = dict(zip(FEATURE_NAMES, self.full_scaler.transform(x_all)[0]))
        slowness, instability = clinical_indices(z)
        sev = self.severity_fis(p, slowness, instability)
        return dict(prob=p, slowness=slowness, instability=instability, severity=sev,
                    band=severity_band(sev), score=100 - sev,
                    speech_rate=feats.get("speech_rate", np.nan),
                    pause_ratio=feats.get("pause_ratio", np.nan),
                    duration_s=feats.get("duration_s", np.nan),
                    voiced_frac=feats.get("voiced_frac", np.nan), z=z)

    def assess(self, audio, sr=None):
        return self.assess_features(extract_features(audio, sr))

    # ---------- persistence ----------
    def save(self, path):
        torch.save(dict(selected=self.selected, hidden=self.hidden, dropout=self.dropout, mdc=self.mdc,
                        scaler=self.scaler.state(), full_scaler=self.full_scaler.state(),
                        state_dict=self.model.state_dict()), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        o = cls(d["selected"], d["hidden"], d["dropout"], d.get("mdc", 10.0))
        o.scaler = ControlScaler.from_state(d["scaler"])
        o.full_scaler = ControlScaler.from_state(d["full_scaler"])
        o.model = MLP(len(o.selected), o.hidden, o.dropout)
        o.model.load_state_dict(d["state_dict"])
        o.model.eval()
        return o
