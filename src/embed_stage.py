"""Embedding stage of this project (GPU recommended).

Writes results/embeddings/<dataset>/<checkpoint>__<condition>.npz for
  text        class-prompt embeddings
  clean       clean clips
  <cond>      every noisy test condition (white and DEMAND test environments x SNR)
  aug-white   one white-noise copy of every clip (used only as support / validation copies)
  aug-real    one DEMAND copy of every clip, from the augmentation environments only
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .embed import embed_audio, embed_text, load_model, save_emb, sha256
from . import realnoise as rn
from .datasets import Dataset, load_demand


def emb_dir_for(cfg, dataset: str) -> Path:
    return Path(cfg["results_dir"]) / "embeddings" / dataset


class ClipView:
    """Array-like view that yields clip i (repeat-padded to 10 s for variable-length datasets)."""

    def __init__(self, ds: Dataset, pad_to: int | None):
        self.ds, self.pad_to = ds, pad_to

    def __len__(self):
        return len(self.ds.meta)

    def __getitem__(self, i):
        return self.ds.clip(i)


def _research_copy(cfg, ds_name: str, ckpt: str, cond: str, dest: Path) -> bool:
    """ESC-50: re-use the research repository's embeddings (same model, audio and noise seeds), if available."""
    if ds_name != "esc50":
        return False
    names = {"clean": "clean", "aug-white": "aug"}
    if cond.startswith("white_"):
        names[cond] = cond
    if cond not in names:
        return False
    if not cfg.get("research_embeddings_dir"):
        return False
    src = Path(cfg["research_embeddings_dir"]) / f"{ckpt}__{names[cond]}.npz"
    if not src.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    print(f"[embed] {ds_name} {cond}: copied from {src}")
    return True


def measure_encoder(cfg, model, view, finish, device: str) -> dict:
    """CLAP audio-encoder latency (batch 1 and batched), throughput and peak memory; optional CPU latency."""
    import time

    import torch

    rc = cfg.get("resources", {})
    n = min(rc.get("latency_clips", 50), len(view))
    clips = np.stack([finish(view[i]) for i in range(n)]).astype(np.float32)
    bs = cfg["embed"]["batch_size"]

    def timed(m, dev, n_clips):
        cuda = dev.startswith("cuda") and torch.cuda.is_available()
        sync = torch.cuda.synchronize if cuda else (lambda: None)
        out = {}
        with torch.no_grad():
            for i in range(min(3, n_clips)):
                m.get_audio_embedding_from_data(clips[i:i + 1], use_tensor=False)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            ts = []
            for i in range(n_clips):
                sync()
                t = time.perf_counter()
                m.get_audio_embedding_from_data(clips[i:i + 1], use_tensor=False)
                sync()
                ts.append(1000 * (time.perf_counter() - t))
            out["latency_bs1_ms_median"] = float(np.median(ts))
            out["latency_bs1_ms_p90"] = float(np.percentile(ts, 90))
            if cuda:
                out["peak_mem_bs1_MB"] = torch.cuda.max_memory_allocated() / 2**20
                torch.cuda.reset_peak_memory_stats()
                sync()
                t = time.perf_counter()
                for s in range(0, n_clips, bs):
                    m.get_audio_embedding_from_data(clips[s:s + bs], use_tensor=False)
                sync()
                out["per_clip_ms_batched"] = 1000 * (time.perf_counter() - t) / n_clips
                out[f"peak_mem_bs{bs}_MB"] = torch.cuda.max_memory_allocated() / 2**20
                out["gpu"] = torch.cuda.get_device_name(0)
        return out

    res = {"device": device, "n_clips": n, "batch_size": bs,
           "parameters_M": sum(p.numel() for p in model.model.parameters()) / 1e6 if hasattr(model, "model") else None}
    res[device.split(":")[0]] = timed(model, device, n)
    if rc.get("cpu_latency_clips", 0) and device != "cpu":
        cpu_model, _ = load_model(cfg, cfg["main_checkpoint"], "cpu")
        res["cpu"] = timed(cpu_model, "cpu", min(rc["cpu_latency_clips"], n))
        res["cpu"]["threads"] = torch.get_num_threads()
        del cpu_model
    return res


def run_embed(cfg, ds: Dataset, device: str):
    out = emb_dir_for(cfg, ds.name)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = cfg["main_checkpoint"]
    bs = cfg["embed"]["batch_size"]
    ds.meta[["filename", "fold", "label", "class_name"]].to_csv(out / "meta.csv", index=False)
    snr_range = tuple(cfg["noise"]["aug_snr_range_db"])
    # Variable-length clips are repeat-padded to 10 s exactly as laion_clap would do, so that they
    # can be batched; fixed-length ESC-50 clips are passed unchanged (laion_clap pads them itself).
    pad_to = None if ds.name == "esc50" else 10 * cfg["sample_rate"]
    finish = (lambda w: rn.repeat_pad(w, pad_to)) if pad_to else (lambda w: w)
    view = ClipView(ds, pad_to)

    todo = [("clean", None)] + [(c, (s, snr)) for c, s, snr in rn.test_conditions(cfg)] + \
           [(m, ("missing", None)) for m in rn.missing_conditions(cfg)] + [("aug-white", None), ("aug-real", None)]
    todo = [(c, a) for c, a in todo
            if not (out / f"{ckpt}__{c}.npz").exists() and not _research_copy(cfg, ds.name, ckpt, c, out / f"{ckpt}__{c}.npz")]

    model = None
    if todo or not (out / f"{ckpt}__text.npz").exists():
        model, path = load_model(cfg, ckpt, device)
        prompts = [cfg["template"].format(c) for c in ds.classes]
        save_emb(out / f"{ckpt}__text.npz", embed_text(model, prompts)[None], templates=np.array([cfg["template"]]))
        info = Path(cfg["results_dir"]) / "checkpoints.json"
        if not info.exists():
            info.parent.mkdir(parents=True, exist_ok=True)
            info.write_text(json.dumps({ckpt: {"file": path.name, "sha256": sha256(path)}}, indent=2))

    envs_needed = {a[0] for _, a in todo if a and a[0] not in ("white", "missing")}
    if any(c == "aug-real" for c, _ in todo):
        envs_needed |= set(cfg["demand"]["aug_envs"])
    demand = load_demand(cfg, sorted(envs_needed))

    for cond, arg in todo:
        extra = {}
        if cond == "clean":
            tf = lambda i, w: finish(w)
        elif cond == "aug-white":
            snrs = np.zeros(len(view), dtype=np.float32)

            def tf(i, w, snrs=snrs):
                y, snrs[i] = rn.aug_white(ds.name, i, w, snr_range)
                return finish(y)
            extra = {"snr_db": snrs}
        elif cond == "aug-real":
            snrs = np.zeros(len(view), dtype=np.float32)
            envs = np.empty(len(view), dtype=object)
            aug_envs = list(cfg["demand"]["aug_envs"])

            def tf(i, w, snrs=snrs, envs=envs):
                y, snrs[i], envs[i] = rn.aug_real(ds.name, i, w, snr_range, demand, aug_envs)
                return finish(y)
            extra = {"snr_db": snrs, "env": envs}
        elif arg[0] == "missing":
            def tf(i, w, kind=cond):
                return finish(rn.missing_mix(ds.name, i, kind, w, cfg["sample_rate"]))
        else:
            src, snr = arg

            def tf(i, w, src=src, snr=snr):
                return finish(rn.test_mix(ds.name, i, src, snr, w, demand))
        emb = embed_audio(model, view, bs, tf, desc=f"{ds.name} {cond}")
        if "env" in extra:
            extra["env"] = extra["env"].astype(str)
        save_emb(out / f"{ckpt}__{cond}.npz", emb, **extra)

    res_file = Path(cfg["results_dir"]) / "resources_encoder.json"
    if not res_file.exists() and cfg.get("resources", {}).get("measure", True):
        if model is None:
            model, path = load_model(cfg, ckpt, device)
        res_file.parent.mkdir(parents=True, exist_ok=True)
        res = measure_encoder(cfg, model, view, finish, device)
        res_file.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))

    if model is not None:
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
