"""Datasets: ESC-50, UrbanSound8K and DEMAND noise recordings.

All audio is used at 48 kHz mono, the rate LAION-CLAP expects.
"""
from __future__ import annotations

import hashlib
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import download, load_meta as load_esc50_meta, load_waveforms as load_esc50_waves


@dataclass
class Dataset:
    name: str
    meta: pd.DataFrame        # one row per clip: filename, fold, label, class_name
    classes: list[str]        # class names, index = label
    folds: list[int]
    waves: np.ndarray         # (N, max_samples) audio, float32 or int16 (see `scale`)
    lengths: np.ndarray       # valid samples per clip
    scale: float = 1.0        # waves * scale -> float audio in [-1, 1]

    def clip(self, i: int) -> np.ndarray:
        return np.asarray(self.waves[i][: self.lengths[i]], dtype=np.float32) * self.scale


def resolve_paths(cfg) -> dict:
    """Shared folders of the research repository are used only if they exist; otherwise local folders."""
    import os

    def pick(path, fallback):
        return path if path and os.path.isdir(path) else fallback

    cfg["checkpoint_dir"] = pick(cfg.get("checkpoint_dir"), "checkpoints")
    esc = cfg["datasets"]["esc50"]
    esc["data_dir"] = pick(esc.get("data_dir"), cfg["data_dir"])
    if not os.path.isdir(cfg.get("research_embeddings_dir") or ""):
        cfg["research_embeddings_dir"] = None
    return cfg


def val_fold(test_fold: int, folds: list[int]) -> int:
    """Next fold (cyclic) is used for hyper-parameter selection."""
    return folds[(folds.index(test_fold) + 1) % len(folds)]


# ---------------------------------------------------------------- ESC-50

def load_esc50(cfg) -> Dataset:
    dcfg = cfg["datasets"]["esc50"]
    c = {"data_dir": dcfg.get("data_dir") or cfg["data_dir"], "esc50_url": dcfg["url"], "sample_rate": cfg["sample_rate"],
         "clip_seconds": dcfg["clip_seconds"]}
    meta = load_esc50_meta(c)
    waves = load_esc50_waves(c, meta)
    classes = meta.drop_duplicates("label").sort_values("label")["class_name"].tolist()
    lengths = np.full(len(meta), waves.shape[1], dtype=np.int64)
    return Dataset("esc50", meta, classes, dcfg["folds"], waves, lengths)


# ---------------------------------------------------------------- UrbanSound8K

def _md5(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def us8k_root(cfg) -> Path:
    return Path(cfg["data_dir"]) / "UrbanSound8K"


def ensure_us8k(cfg) -> Path:
    root = us8k_root(cfg)
    if (root / "metadata" / "UrbanSound8K.csv").exists():
        return root
    dcfg = cfg["datasets"]["us8k"]
    tgz = download(dcfg["url"], Path(cfg["data_dir"]) / "UrbanSound8K.tar.gz")
    if dcfg.get("md5"):
        print("[data] checking UrbanSound8K md5 ...")
        got = _md5(tgz)
        if got != dcfg["md5"]:
            raise RuntimeError(f"md5 mismatch for {tgz}: {got} (expected {dcfg['md5']}); delete it and retry")
    print("[data] extracting UrbanSound8K (a few minutes) ...")
    with tarfile.open(tgz, "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(cfg["data_dir"], filter="data")
        else:
            tf.extractall(cfg["data_dir"])
    if not (root / "metadata" / "UrbanSound8K.csv").exists():
        raise FileNotFoundError(f"UrbanSound8K metadata not found under {root}")
    return root


def load_us8k_meta(cfg) -> pd.DataFrame:
    root = ensure_us8k(cfg)
    m = pd.read_csv(root / "metadata" / "UrbanSound8K.csv")
    m = m.rename(columns={"slice_file_name": "filename", "classID": "label", "class": "category"})
    m["label"] = m["label"].astype(int)
    m["fold"] = m["fold"].astype(int)
    m["class_name"] = m["category"].str.replace("_", " ")
    return m.sort_values(["fold", "filename"]).reset_index(drop=True)


def load_us8k(cfg) -> Dataset:
    dcfg = cfg["datasets"]["us8k"]
    meta = load_us8k_meta(cfg)
    sr = cfg["sample_rate"]
    n_max = sr * dcfg["clip_seconds"]
    cache = Path(cfg["data_dir"]) / f"us8k_{sr // 1000}k_int16.npy"
    len_cache = Path(cfg["data_dir"]) / f"us8k_{sr // 1000}k_lengths.npy"
    if cache.exists() and len_cache.exists():
        waves = np.load(cache, mmap_mode="r")
        lengths = np.load(len_cache)
        if waves.shape == (len(meta), n_max) and len(lengths) == len(meta):
            return _us8k_dataset(meta, dcfg, waves, lengths)

    import librosa

    root = us8k_root(cfg)
    print(f"[data] resampling {len(meta)} UrbanSound8K clips to {sr} Hz (one-time, cached in {cache}) ...")
    waves = np.lib.format.open_memmap(cache, mode="w+", dtype=np.int16, shape=(len(meta), n_max))
    lengths = np.zeros(len(meta), dtype=np.int64)
    for i, (fn, fold) in enumerate(zip(meta["filename"], meta["fold"])):
        y, _ = librosa.load(root / "audio" / f"fold{fold}" / fn, sr=sr, mono=True)
        y = np.clip(y[:n_max], -1.0, 1.0)
        if len(y) == 0:
            y = np.zeros(1, dtype=np.float32)
        waves[i, : len(y)] = np.round(y * 32767).astype(np.int16)
        lengths[i] = len(y)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(meta)}")
    waves.flush()
    del waves
    np.save(len_cache, lengths)
    return _us8k_dataset(meta, dcfg, np.load(cache, mmap_mode="r"), lengths)


def _us8k_dataset(meta, dcfg, waves, lengths) -> Dataset:
    classes = meta.drop_duplicates("label").sort_values("label")["class_name"].tolist()
    assert len(classes) == 10
    return Dataset("us8k", meta, classes, dcfg["folds"], waves, lengths, scale=1.0 / 32767)


def load_dataset(cfg, name: str) -> Dataset:
    return {"esc50": load_esc50, "us8k": load_us8k}[name](cfg)


# ---------------------------------------------------------------- DEMAND

def demand_file(cfg, env: str) -> Path:
    return Path(cfg["data_dir"]) / "DEMAND" / f"{env}_ch{cfg['demand']['channel']:02d}_48k.npy"


def ensure_demand_env(cfg, env: str) -> Path:
    """Downloads one DEMAND environment and keeps a single channel as a float32 .npy file."""
    out = demand_file(cfg, env)
    if out.exists():
        return out
    import soundfile as sf

    zpath = download(cfg["demand"]["url"].format(env=env), Path(cfg["data_dir"]) / "DEMAND" / f"{env}_48k.zip")
    want = f"ch{cfg['demand']['channel']:02d}.wav"
    with zipfile.ZipFile(zpath) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(want)]
        if not names:
            raise FileNotFoundError(f"{want} not found in {zpath}: {zf.namelist()[:5]} ...")
        with zf.open(names[0]) as fh:
            y, sr = sf.read(fh, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y[:, 0]
    if sr != cfg["sample_rate"]:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=cfg["sample_rate"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, y.astype(np.float32))
    print(f"[data] DEMAND {env}: {len(y) / cfg['sample_rate']:.0f} s")
    return out


def load_demand(cfg, envs) -> dict[str, np.ndarray]:
    return {e: np.load(ensure_demand_env(cfg, e), mmap_mode="r") for e in envs}
