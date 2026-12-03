"""Real-time small-data BCI classifiers: Shrinkage LDA, Riemannian MDM, & Compact EEGNet."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg as sp_linalg
from scipy import signal as sp_signal

from .models import EEG_BANDS

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def extract_ml_features(win_2ch: np.ndarray, fs: float) -> np.ndarray:
    """Extract 16-dim spectral + asymmetry + engagement vector from a `(2, T)` window."""
    arr = np.asarray(win_2ch, dtype=float)
    if arr.ndim == 1:
        arr = np.vstack([arr, arr])
    elif arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    if arr.shape[0] == 1:
        arr = np.vstack([arr, arr])

    n_samp = arr.shape[1]
    if n_samp < 16:
        return np.zeros(16, dtype=float)

    nperseg = min(n_samp, max(32, int(round(fs))))
    noverlap = min(nperseg - 1, nperseg // 2)
    f, p1 = sp_signal.welch(arr[0] - np.mean(arr[0]), fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, p2 = sp_signal.welch(arr[1] - np.mean(arr[1]), fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)

    b1: dict[str, float] = {}
    b2: dict[str, float] = {}
    feats: list[float] = []
    for bname, blo, bhi in EEG_BANDS:
        m = (f >= blo) & (f <= bhi)
        v1 = max(1e-6, _trapz(p1[m], f[m]))
        v2 = max(1e-6, _trapz(p2[m], f[m]))
        b1[bname] = v1
        b2[bname] = v2
        feats.append(float(np.log10(v1)))
        feats.append(float(np.log10(v2)))

    # 3 asymmetries (Theta, Alpha, Beta) + 1 engagement index = 16 dims
    for bname in ("theta", "alpha", "beta"):
        feats.append(float(np.log(b2[bname]) - np.log(b1[bname])))
    eng = (b1["beta"] + b2["beta"]) / max(1e-6, b1["alpha"] + b2["alpha"] + b1["theta"] + b2["theta"])
    feats.append(float(np.log10(max(1e-4, eng))))
    return np.asarray(feats, dtype=float)


class ShrinkageLDAClassifier:
    """Analytical Shrinkage Linear Discriminant Analysis on 16 spectral/asymmetry features."""

    def __init__(self, fs: float = 200.0, shrinkage: float = 0.22) -> None:
        self.fs = float(fs)
        self.shrinkage = float(np.clip(shrinkage, 0.02, 0.95))
        self._mean = np.zeros(16, dtype=float)
        self._std = np.ones(16, dtype=float)
        self._w = np.zeros(16, dtype=float)
        self._b = 0.0
        self.fitted = False

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "ShrinkageLDAClassifier":
        X = np.vstack([extract_ml_features(w, self.fs) for w in windows])
        y_arr = np.asarray(y, dtype=int)
        self._mean = np.mean(X, axis=0)
        self._std = np.where(np.std(X, axis=0) > 1e-6, np.std(X, axis=0), 1.0)
        Xs = (X - self._mean) / self._std

        x0 = Xs[y_arr == 0]
        x1 = Xs[y_arr == 1]
        if len(x0) == 0 or len(x1) == 0:
            raise ValueError("Need at least 1 trial in both Class 0 and Class 1.")

        mu0 = np.mean(x0, axis=0)
        mu1 = np.mean(x1, axis=0)
        d = Xs.shape[1]

        cov0 = np.cov(x0, rowvar=False, bias=True) if len(x0) > 1 else np.eye(d) * 0.25
        cov1 = np.cov(x1, rowvar=False, bias=True) if len(x1) > 1 else np.eye(d) * 0.25
        n_tot = max(2, len(x0) + len(x1))
        sw = (len(x0) * cov0 + len(x1) * cov1) / n_tot
        avg_var = max(1e-6, float(np.trace(sw) / d))
        sw_shrunk = (1.0 - self.shrinkage) * sw + self.shrinkage * avg_var * np.eye(d) + 1e-5 * np.eye(d)

        w = sp_linalg.solve(sw_shrunk, mu1 - mu0, assume_a="pos")
        # Normalize projection margin gently for calibrated logistic probabilities
        proj_0 = float(np.dot(w, mu0))
        proj_1 = float(np.dot(w, mu1))
        mid = 0.5 * (mu0 + mu1)
        prior_term = float(np.log((len(x1) + 0.5) / (len(x0) + 0.5)))

        scale = 2.0 / max(0.25, abs(proj_1 - proj_0)) if abs(proj_1 - proj_0) > 4.0 else 1.0
        self._w = w * scale
        self._b = float(-np.dot(self._w, mid) + prior_term)
        self.fitted = True
        return self

    def predict_proba_one(self, win_2ch: np.ndarray) -> float:
        if not self.fitted:
            return 0.5
        x = (extract_ml_features(win_2ch, self.fs) - self._mean) / self._std
        logit = float(np.clip(np.dot(self._w, x) + self._b, -20.0, 20.0))
        return float(1.0 / (1.0 + np.exp(-logit)))

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "kind": "shrinkage_lda",
            "fs": self.fs,
            "mean": self._mean.tolist(),
            "std": self._std.tolist(),
            "w": self._w.tolist(),
            "b": float(self._b),
            "fitted": bool(self.fitted),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.fs = float(st.get("fs", self.fs))
        self._mean = np.asarray(st["mean"], dtype=float)
        self._std = np.asarray(st["std"], dtype=float)
        self._w = np.asarray(st["w"], dtype=float)
        self._b = float(st["b"])
        self.fitted = bool(st.get("fitted", True))


class RiemannianMDMClassifier:
    """Minimum Distance to Riemannian Mean (MDM) on bandpass-filtered 2x2 SPD covariances."""

    def __init__(self, fs: float = 200.0, bp_low_hz: float = 7.0, bp_high_hz: float = 32.0) -> None:
        self.fs = float(fs)
        self.bp_low_hz = float(bp_low_hz)
        self.bp_high_hz = float(bp_high_hz)
        nyq = 0.5 * self.fs
        self._sos = (
            sp_signal.butter(3, [min(bp_low_hz, 0.3 * nyq) / nyq, min(bp_high_hz, 0.9 * nyq) / nyq], btype="bandpass", output="sos")
            if nyq > 5.0
            else None
        )
        self._m0 = np.eye(2, dtype=float)
        self._m1 = np.eye(2, dtype=float)
        self._dist_scale = 1.0
        self.fitted = False

    def _window_cov(self, win_2ch: np.ndarray) -> np.ndarray:
        arr = np.asarray(win_2ch, dtype=float)
        if arr.ndim == 1:
            arr = np.vstack([arr, arr])
        elif arr.shape[0] != 2 and arr.shape[1] == 2:
            arr = arr.T
        if arr.shape[0] == 1:
            arr = np.vstack([arr, arr])

        arr = arr - np.mean(arr, axis=1, keepdims=True)
        if self._sos is not None and arr.shape[1] >= 24:
            arr = sp_signal.sosfiltfilt(self._sos, arr, axis=1)
        n_t = max(1, arr.shape[1] - 1)
        cov = (arr @ arr.T) / float(n_t)
        reg = max(1e-6, 1e-4 * float(np.trace(cov) / 2.0))
        return 0.5 * (cov + cov.T) + reg * np.eye(2)

    @staticmethod
    def _spd_logm(c: np.ndarray) -> np.ndarray:
        vals, vecs = sp_linalg.eigh(c)
        vals = np.maximum(vals, 1e-9)
        return (vecs * np.log(vals)) @ vecs.T

    @staticmethod
    def _spd_expm(m: np.ndarray) -> np.ndarray:
        vals, vecs = sp_linalg.eigh(m)
        vals = np.clip(vals, -20.0, 20.0)
        return (vecs * np.exp(vals)) @ vecs.T

    @staticmethod
    def _spd_inv_sqrt(c: np.ndarray) -> np.ndarray:
        vals, vecs = sp_linalg.eigh(c)
        vals = np.maximum(vals, 1e-9)
        return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T

    @classmethod
    def _riemann_distance(cls, a: np.ndarray, b: np.ndarray) -> float:
        a_inv_s = cls._spd_inv_sqrt(a)
        inner = 0.5 * ((a_inv_s @ b @ a_inv_s) + (a_inv_s @ b @ a_inv_s).T)
        vals = np.maximum(sp_linalg.eigvalsh(inner), 1e-9)
        return float(np.sqrt(np.sum(np.log(vals) ** 2)))

    @classmethod
    def _log_euclidean_mean(cls, covs: list[np.ndarray]) -> np.ndarray:
        logs = [cls._spd_logm(c) for c in covs]
        return cls._spd_expm(np.mean(logs, axis=0))

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "RiemannianMDMClassifier":
        y_arr = np.asarray(y, dtype=int)
        c0 = [self._window_cov(w) for w, lbl in zip(windows, y_arr) if lbl == 0]
        c1 = [self._window_cov(w) for w, lbl in zip(windows, y_arr) if lbl == 1]
        if not c0 or not c1:
            raise ValueError("Need at least 1 trial in both Class 0 and Class 1.")
        self._m0 = self._log_euclidean_mean(c0)
        self._m1 = self._log_euclidean_mean(c1)
        d_centroids = self._riemann_distance(self._m0, self._m1)
        self._dist_scale = 2.5 / max(0.15, d_centroids)
        self.fitted = True
        return self

    def predict_proba_one(self, win_2ch: np.ndarray) -> float:
        if not self.fitted:
            return 0.5
        c = self._window_cov(win_2ch)
        d0 = self._riemann_distance(c, self._m0)
        d1 = self._riemann_distance(c, self._m1)
        # Softmax of negative squared geodesic distances
        diff = float(np.clip(self._dist_scale * (d0**2 - d1**2), -20.0, 20.0))
        return float(1.0 / (1.0 + np.exp(-diff)))

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "kind": "riemannian_mdm",
            "fs": self.fs,
            "m0": self._m0.tolist(),
            "m1": self._m1.tolist(),
            "dist_scale": self._dist_scale,
            "fitted": bool(self.fitted),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.fs = float(st.get("fs", self.fs))
        self._m0 = np.asarray(st["m0"], dtype=float)
        self._m1 = np.asarray(st["m1"], dtype=float)
        self._dist_scale = float(st.get("dist_scale", 1.0))
        self.fitted = bool(st.get("fitted", True))


if _HAS_TORCH:
    class _CompactEEGNetTorch(nn.Module):
        """Compact 2-channel PyTorch EEGNet (F1=4 temporal, D=2 spatial, F2=8 separable)."""

        def __init__(self, n_chans: int = 2, n_classes: int = 2, fs: float = 200.0) -> None:
            super().__init__()
            f1, d_mult, f2 = 4, 2, 8
            k_temp = max(15, int(round(0.25 * fs)) | 1)
            k_sep = max(7, int(round(0.08 * fs)) | 1)
            self.block1 = nn.Sequential(
                nn.Conv2d(1, f1, (1, k_temp), padding=(0, k_temp // 2), bias=False),
                nn.BatchNorm2d(f1),
                nn.Conv2d(f1, f1 * d_mult, (n_chans, 1), groups=f1, bias=False),
                nn.BatchNorm2d(f1 * d_mult),
                nn.ELU(),
                nn.AvgPool2d((1, 4)),
                nn.Dropout(0.25),
            )
            self.block2 = nn.Sequential(
                nn.Conv2d(f1 * d_mult, f1 * d_mult, (1, k_sep), padding=(0, k_sep // 2), groups=f1 * d_mult, bias=False),
                nn.Conv2d(f1 * d_mult, f2, (1, 1), bias=False),
                nn.BatchNorm2d(f2),
                nn.ELU(),
                nn.AdaptiveAvgPool2d((1, 4)),
                nn.Dropout(0.25),
            )
            self.classifier = nn.Linear(f2 * 4, n_classes)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            z = self.block1(x)
            z = self.block2(z)
            return self.classifier(z.flatten(1))


class CompactEEGNetClassifier:
    """Plug-and-play 2-channel Compact EEGNet (PyTorch CPU) for ERPs & oscillatory states."""

    def __init__(self, fs: float = 200.0, epochs: int = 45, lr: float = 5e-3) -> None:
        self.fs = float(fs)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.fitted = False
        self._net: Any = None
        self._fallback: ShrinkageLDAClassifier | None = None

    @staticmethod
    def _prep_batch(windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        arr = arr - np.mean(arr, axis=2, keepdims=True)
        # Scale by shared window std across channels so C3 vs C4 amplitude asymmetry is preserved
        sd = np.std(arr, axis=(1, 2), keepdims=True)
        arr = arr / np.maximum(sd, 1e-5)
        return arr[:, None, :, :]  # (B, 1, 2, T)

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "CompactEEGNetClassifier":
        if not _HAS_TORCH:
            self._fallback = ShrinkageLDAClassifier(self.fs).fit(windows, y)
            self.fitted = True
            return self

        torch.manual_seed(42)
        x_np = self._prep_batch(windows)
        y_arr = np.asarray(y, dtype=np.int64)
        n_ch = x_np.shape[2]

        net = _CompactEEGNetTorch(n_chans=n_ch, n_classes=2, fs=self.fs)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)
        crit = nn.CrossEntropyLoss()

        xt = torch.from_numpy(x_np)
        yt = torch.from_numpy(y_arr)
        bs = max(2, min(16, len(xt)))

        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                logits = net(xt[idx])
                loss = crit(logits, yt[idx])
                loss.backward()
                opt.step()
        net.eval()
        self._net = net
        self.fitted = True
        return self

    def predict_proba_one(self, win_2ch: np.ndarray) -> float:
        if not self.fitted:
            return 0.5
        if self._fallback is not None:
            return self._fallback.predict_proba_one(win_2ch)
        if not _HAS_TORCH or self._net is None:
            return 0.5

        arr = np.asarray(win_2ch, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.vstack([arr, arr])
        elif arr.shape[0] != 2 and arr.shape[1] == 2:
            arr = arr.T
        xb = self._prep_batch(arr[None, :, :])
        with torch.no_grad():
            logits = self._net(torch.from_numpy(xb))
            probs = torch.softmax(logits, dim=1)
            return float(probs[0, 1].item())

    def to_state_dict(self) -> dict[str, Any]:
        if _HAS_TORCH and self._net is not None:
            weights = {k: v.detach().cpu().numpy().tolist() for k, v in self._net.state_dict().items()}
            return {"kind": "eegnet", "fs": self.fs, "torch_weights": weights, "fitted": True}
        return {"kind": "eegnet_fallback", "fs": self.fs, "fallback": self._fallback.to_state_dict() if self._fallback else None}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.fs = float(st.get("fs", self.fs))
        if _HAS_TORCH and "torch_weights" in st:
            net = _CompactEEGNetTorch(n_chans=2, n_classes=2, fs=self.fs)
            sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in st["torch_weights"].items()}
            net.load_state_dict(sd)
            net.eval()
            self._net = net
            self.fitted = True
        elif st.get("fallback"):
            fb = ShrinkageLDAClassifier(self.fs)
            fb.load_state_dict(st["fallback"])
            self._fallback = fb
            self.fitted = True


class LiveClassifierManager:
    """Manages labeled trial capture, stratified K-fold CV, & live + new-trial evaluation."""

    def __init__(self, fs: float = 200.0, model_type: str = "shrinkage_lda") -> None:
        self.fs = max(float(fs), 10.0)
        self.model_type = str(model_type)
        self._X: list[np.ndarray] = []
        self._y: list[int] = []
        self._model: ShrinkageLDAClassifier | RiemannianMDMClassifier | CompactEEGNetClassifier | None = None
        self.cv_accuracy: float | None = None
        self.last_prob: float = 0.5
        self.eval_correct: int = 0
        self.eval_total: int = 0
        self.status_msg: str = "Untrained (add Class 0 & Class 1 trials)."

    def _make_model(self, kind: str) -> Any:
        if kind == "riemannian_mdm":
            return RiemannianMDMClassifier(fs=self.fs)
        if kind == "eegnet":
            return CompactEEGNetClassifier(fs=self.fs)
        return ShrinkageLDAClassifier(fs=self.fs)

    def set_model_type(self, model_type: str) -> None:
        if model_type != self.model_type:
            self.model_type = str(model_type)
            self._model = None
            self.cv_accuracy = None
            self.last_prob = 0.5

    def add_trial(self, win_2ch: np.ndarray, label: int) -> tuple[int, int]:
        arr = np.asarray(win_2ch, dtype=float)
        if arr.ndim == 1:
            arr = np.vstack([arr, arr])
        elif arr.shape[0] != 2 and arr.shape[1] == 2:
            arr = arr.T
        if arr.shape[0] == 1:
            arr = np.vstack([arr, arr])
        self._X.append(arr.copy())
        self._y.append(1 if int(label) == 1 else 0)
        return self.trial_counts()

    def trial_counts(self) -> tuple[int, int]:
        n0 = sum(1 for lbl in self._y if lbl == 0)
        n1 = sum(1 for lbl in self._y if lbl == 1)
        return n0, n1

    def clear_trials(self) -> None:
        self._X.clear()
        self._y.clear()
        self._model = None
        self.cv_accuracy = None
        self.last_prob = 0.5
        self.reset_eval()
        self.status_msg = "Cleared trials."

    def reset_eval(self) -> None:
        self.eval_correct = 0
        self.eval_total = 0

    def train(self) -> dict[str, Any]:
        n0, n1 = self.trial_counts()
        if n0 < 3 or n1 < 3:
            raise ValueError(f"Need at least 3 trials per class (currently C0={n0}, C1={n1}).")

        min_len = min(x.shape[1] for x in self._X)
        X = np.stack([x[:, -min_len:] for x in self._X], axis=0)
        y = np.asarray(self._y, dtype=int)

        # Stratified K-Fold Cross-Validation
        k_folds = max(2, min(5, n0, n1))
        idx0 = np.where(y == 0)[0]
        idx1 = np.where(y == 1)[0]
        folds0 = np.array_split(idx0, k_folds)
        folds1 = np.array_split(idx1, k_folds)
        correct = 0
        total = 0
        for f_i in range(k_folds):
            val_idx = np.concatenate([folds0[f_i], folds1[f_i]])
            tr_mask = np.ones(len(y), dtype=bool)
            tr_mask[val_idx] = False
            m_cv = self._make_model(self.model_type)
            m_cv.fit(X[tr_mask], y[tr_mask])
            for vi in val_idx:
                p = m_cv.predict_proba_one(X[vi])
                pred = 1 if p >= 0.5 else 0
                correct += int(pred == int(y[vi]))
                total += 1
        self.cv_accuracy = float(correct / max(1, total))

        model = self._make_model(self.model_type)
        model.fit(X, y)
        self._model = model
        self.status_msg = f"Trained {self.model_type} (C0={n0}, C1={n1}) | CV={100*self.cv_accuracy:.1f}%"
        return {"cv_accuracy": self.cv_accuracy, "n0": n0, "n1": n1, "model_type": self.model_type}

    def predict_proba(self, win_2ch: np.ndarray) -> float:
        if self._model is None or not self._model.fitted:
            self.last_prob = 0.5
            return 0.5
        p = float(self._model.predict_proba_one(win_2ch))
        self.last_prob = float(np.clip(p, 0.0, 1.0))
        return self.last_prob

    def record_eval_trial(self, true_label: int) -> dict[str, Any]:
        pred = 1 if self.last_prob >= 0.5 else 0
        self.eval_total += 1
        if pred == (1 if int(true_label) == 1 else 0):
            self.eval_correct += 1
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        n0, n1 = self.trial_counts()
        eval_acc = (self.eval_correct / self.eval_total) if self.eval_total > 0 else None
        return {
            "model_type": self.model_type,
            "trained": bool(self._model is not None and self._model.fitted),
            "n0": n0,
            "n1": n1,
            "cv_accuracy": self.cv_accuracy,
            "last_prob": self.last_prob,
            "eval_correct": self.eval_correct,
            "eval_total": self.eval_total,
            "eval_accuracy": eval_acc,
            "status_msg": self.status_msg,
            "torch_available": _HAS_TORCH,
        }

    def save_weights(self, path: Path) -> Path:
        if self._model is None or not self._model.fitted:
            raise RuntimeError("Train a classifier before saving weights.")
        payload = {"version": 1, "model_type": self.model_type, "cv_accuracy": self.cv_accuracy, "state": self._model.to_state_dict()}
        p = Path(path)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    def load_weights(self, path: Path) -> dict[str, Any]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        mtype = str(payload.get("model_type", "shrinkage_lda"))
        self.model_type = mtype
        m = self._make_model(mtype)
        m.load_state_dict(payload["state"])
        self._model = m
        self.cv_accuracy = payload.get("cv_accuracy")
        self.status_msg = f"Loaded {mtype} weights" + (f" (CV={100*self.cv_accuracy:.1f}%)" if self.cv_accuracy is not None else "")
        return self.get_status()
