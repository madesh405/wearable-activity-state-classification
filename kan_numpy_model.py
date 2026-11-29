"""NumPy-only inference for a small spline-based KAN classifier.

The weights are trained separately. This module intentionally avoids PyTorch
at inference time so it can run in a lightweight Raspberry Pi environment.
"""
import numpy as np


class KANClassifier:
    """A compact two-layer KAN-style model with piecewise-linear edge splines."""

    def __init__(self, x_mean, x_scale, coef1, bias1, coef2, bias2,
                 grid1=(-3.5, 3.5), grid2=(-1.0, 1.0)):
        self.x_mean = np.asarray(x_mean, dtype=np.float64)
        self.x_scale = np.asarray(x_scale, dtype=np.float64)
        self.coef1 = np.asarray(coef1, dtype=np.float64)
        self.bias1 = np.asarray(bias1, dtype=np.float64)
        self.coef2 = np.asarray(coef2, dtype=np.float64)
        self.bias2 = np.asarray(bias2, dtype=np.float64)
        self.grid1 = tuple(float(v) for v in grid1)
        self.grid2 = tuple(float(v) for v in grid2)

    @staticmethod
    def _basis(x, n_basis, lo, hi):
        x = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
        t = (x - lo) / (hi - lo) * (n_basis - 1)
        i0 = np.floor(t).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_basis - 1)
        frac = (t - i0)[..., None]
        eye = np.eye(n_basis, dtype=np.float64)
        return eye[i0] * (1.0 - frac) + eye[i1] * frac

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self.x_mean):
            raise ValueError(f"Expected {len(self.x_mean)} features, got {X.shape[1]}")
        z = (X - self.x_mean) / self.x_scale
        b1 = self._basis(z, self.coef1.shape[-1], *self.grid1)
        # b1: [batch, input feature, spline knot]
        h = np.einsum("bik,ihk->bh", b1, self.coef1) + self.bias1
        h = np.tanh(h)
        b2 = self._basis(h, self.coef2.shape[-1], *self.grid2)
        logits = np.einsum("bhk,hck->bc", b2, self.coef2) + self.bias2
        return logits

    def predict_proba(self, X):
        logits = self.decision_function(X)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(np.clip(logits, -60.0, 60.0))
        return ex / np.sum(ex, axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
