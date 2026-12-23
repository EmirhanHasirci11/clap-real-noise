"""Cross-modal few-shot classifiers on frozen CLAP embeddings, including the proposed method.

Two sources of evidence for the class of an audio clip x:
  * text:  zero-shot CLAP, p_text(y | x) = softmax(100 * cos(audio(x), text(prompt_y)))
  * audio: a logistic-regression probe trained on the K labelled support clips (and their noisy copies),
           p_audio(y | x)

Fixed fusion (ens):   score = (1 - w) * log p_text + w * log p_audio,  one weight w chosen on validation data.

Noise-aware fusion (naf, proposed):
    score = (1 - w(x)) * log p_text + w(x) * log p_audio,   w(x) = w_clean + (w_noisy - w_clean) * n(x)
where n(x) in [0, 1] is an estimate of how corrupted clip x is, predicted from its CLAP audio embedding by a
ridge regressor. The regressor is trained without labels, on clean clips and their noise-augmented copies
whose SNR is known by construction; it never sees the test noise. w_clean and w_noisy are chosen on the
validation fold. Motivation: the text route depends on cross-modal audio-text alignment, which noise breaks
faster than the audio-audio similarity of a probe trained on noisy copies, so the best weight moves towards
the audio evidence as the input gets noisier.

Missing classes (no support clip): the probe cannot score them, so its distribution is completed with the
zero-shot distribution over those classes (back-off), in proportion to the share of classes without examples.
"""
from __future__ import annotations

import numpy as np

from . import fewshot as fs

SNR_CAP_DB = 30.0  # clean clips are treated as this SNR when fitting the noise estimator


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax_np(z: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(z))


def text_logp(A, T, scale) -> np.ndarray:
    return log_softmax(fs.zs_logits(A, T, scale))


def probe_logp(clf, A: np.ndarray, n_cls: int, lz: np.ndarray | None = None) -> np.ndarray:
    """Probe log-probabilities over all classes; classes without support clips back off to zero-shot."""
    seen = np.zeros(n_cls, dtype=bool)
    seen[clf.classes_] = True
    lp = np.full((len(A), n_cls), -1e4, dtype=np.float64)
    lp[:, clf.classes_] = clf.predict_log_proba(A)
    if seen.all() or lz is None:
        return lp
    pi = seen.mean()
    pz = np.exp(lz) * (~seen)
    pz = pz / np.maximum(pz.sum(axis=1, keepdims=True), 1e-30)
    return np.log(pi * np.exp(lp) * seen + (1.0 - pi) * pz + 1e-30)


def knn_logits(A, keys, key_y, n_cls, beta) -> np.ndarray:
    """Audio-only cache: the Tip-Adapter affinity vote without the zero-shot term."""
    return np.exp(-beta * (1.0 - A @ keys.T)) @ fs.onehot(key_y, n_cls)


def tune_knn(val_A, val_y, keys, key_y, n_cls, betas):
    best = (None, -1.0)
    for b in betas:
        acc = fs.accuracy(knn_logits(val_A, keys, key_y, n_cls, b), val_y)
        if acc > best[1] + 1e-12:
            best = (b, acc)
    return best


def fuse(lz, lp, w) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == 1:
        w = w[:, None]
    return (1.0 - w) * lz + w * lp


def tune_fixed(lz, lp, y, weights):
    """Fixed fusion weight on validation data. Ties go to the smaller weight (closer to zero-shot)."""
    best = (None, -1.0)
    for w in weights:
        acc = fs.accuracy(fuse(lz, lp, w), y)
        if acc > best[1] + 1e-12:
            best = (w, acc)
    return best


class NoiseEstimator:
    """Predicts how corrupted a clip is (0 = clean, 1 = 0 dB or worse) from its CLAP audio embedding."""

    def __init__(self, alpha: float = 1.0, cap_db: float = SNR_CAP_DB):
        self.alpha, self.cap = alpha, cap_db

    def fit(self, X_clean, X_noisy, snr_noisy):
        from sklearn.linear_model import Ridge

        X = np.concatenate([X_clean, X_noisy])
        t = np.concatenate([np.full(len(X_clean), self.cap), np.minimum(snr_noisy, self.cap)])
        self.model = Ridge(alpha=self.alpha).fit(X, t)
        return self

    def snr(self, A) -> np.ndarray:
        return self.model.predict(A)

    def noisiness(self, A) -> np.ndarray:
        return 1.0 - np.clip(self.snr(A), 0.0, self.cap) / self.cap


def naf_weight(z, w_clean, w_noisy) -> np.ndarray:
    return w_clean + (w_noisy - w_clean) * np.asarray(z)


def tune_naf(lz, lp, z, y, weights):
    """Choose (w_clean, w_noisy) on validation data. Ties go to the pair closest to a fixed weight."""
    best = (None, -1.0, 9.0)
    for wc in weights:
        for wn in weights:
            acc = fs.accuracy(fuse(lz, lp, naf_weight(z, wc, wn)), y)
            gap = abs(wn - wc)
            if acc > best[1] + 1e-12 or (abs(acc - best[1]) <= 1e-12 and gap < best[2]):
                best = ((wc, wn), acc, gap)
    return best[0], best[1]
