"""LAION-CLAP model loading and embedding extraction (from the research project)."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from .data import download


# ---------------------------------------------------------------- checkpoints

def checkpoint_path(cfg, name: str) -> Path:
    path = Path(cfg["checkpoint_dir"]) / f"{name}.pt"
    download(cfg["checkpoint_url"].format(name=name), path)
    return path


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_model(cfg, name: str, device: str):
    import laion_clap  # imported lazily: it downloads tokenizers on import

    path = checkpoint_path(cfg, name)
    fusion = "fusion" in name
    model = laion_clap.CLAP_Module(enable_fusion=fusion, amodel="HTSAT-tiny", device=device)
    model.load_ckpt(str(path), verbose=False)
    model.eval()
    return model, path


# ---------------------------------------------------------------- embeddings

def embed_text(model, prompts: list[str]) -> np.ndarray:
    import torch

    with torch.no_grad():
        return np.asarray(model.get_text_embedding(prompts), dtype=np.float32)


def embed_audio(model, waves, batch_size: int, transform=None, desc: str = "") -> np.ndarray:
    """Embed every row of `waves`; `transform(i, wave)` can corrupt clip i first."""
    import torch

    n = len(waves)
    out = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = range(s, min(n, s + batch_size))
            batch = np.stack([
                transform(i, np.asarray(waves[i], dtype=np.float32)) if transform else np.asarray(waves[i], dtype=np.float32)
                for i in idx
            ])
            out.append(np.asarray(model.get_audio_embedding_from_data(batch, use_tensor=False), dtype=np.float32))
            done = idx[-1] + 1
            if done % (batch_size * 20) == 0 or done == n:
                print(f"  [{desc}] {done}/{n} clips, {time.time() - t0:6.1f} s")
    return np.concatenate(out, axis=0)


def save_emb(path: Path, arr: np.ndarray, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, emb=arr.astype(np.float16), **extra)


def load_emb(path: Path) -> np.ndarray:
    return np.load(path)["emb"].astype(np.float32)
