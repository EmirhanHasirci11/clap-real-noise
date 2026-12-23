"""Single entry point: real background noise, UrbanSound8K and the zero-shot + probe ensemble.

    python run.py --stage all                      # data -> embed -> eval -> report, both datasets
    python run.py --stage all --dataset esc50      # only ESC-50 (re-uses research embeddings)
    python run.py --stage eval report              # CPU only, from saved embeddings
    python run.py --smoke                          # quick end-to-end check -> results_smoke/

Stages: data -> embed -> eval -> report.
Downloads on first use: UrbanSound8K (~5.6 GB, Zenodo) and 8 DEMAND environments (~2.5 GB, Zenodo).
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

from src.datasets import resolve_paths

PACKAGES = ["torch", "torchaudio", "laion_clap", "transformers", "numpy", "librosa", "scikit-learn", "scipy",
            "pandas", "matplotlib", "soundfile", "gradio"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def record_environment(cfg, device):
    """Versions, GPU, git commit and the exact config, next to the results."""
    env = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "command": " ".join(sys.argv),
           "python": sys.version, "platform": platform.platform(), "device": device, "packages": {}}
    for p in PACKAGES:
        try:
            env["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            env["packages"][p] = None
    try:
        import torch
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        env["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                                    stderr=subprocess.DEVNULL).strip()
    except Exception:
        env["git_commit"] = None
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))


def smoke_config(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["results_dir"] = "results_smoke"
    cfg["research_embeddings_dir"] = None
    cfg["demand"]["test_envs"] = cfg["demand"]["test_envs"][:1]
    cfg["noise"]["test_snrs_db"] = [0]
    cfg["fewshot"]["shots"] = [1]
    cfg["fewshot"]["seeds"] = [0]
    cfg["fewshot"]["save_predictions_k"] = 1
    cfg["stress"]["shots"] = [1]
    cfg["stress"]["seeds"] = [0]
    cfg["resources"]["latency_clips"] = 5
    cfg["resources"]["cpu_latency_clips"] = 2
    return cfg


def subset(ds, per_class_fold: int):
    """Smoke test: keep a few clips per class and fold."""
    keep = ds.meta.groupby(["label", "fold"], group_keys=False).head(per_class_fold).index.to_numpy()
    keep.sort()
    ds.meta = ds.meta.loc[keep].reset_index(drop=True)
    ds.waves = np.asarray(ds.waves[keep])
    ds.lengths = np.asarray(ds.lengths[keep])
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--stage", nargs="+", default=["all"], choices=["all", "data", "embed", "eval", "report"])
    ap.add_argument("--dataset", nargs="+", default=["esc50", "us8k"], choices=["esc50", "us8k"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = resolve_paths(yaml.safe_load(open(args.config, encoding="utf-8")))
    if args.smoke:
        cfg = smoke_config(cfg)
    stages = ["data", "embed", "eval", "report"] if "all" in args.stage else args.stage
    set_seed(cfg["seed"])
    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    t0 = time.time()
    loaded, metas = {}, {}
    if "eval" in stages and not ({"data", "embed"} & set(stages)):
        # eval/report only: the clip list saved next to the embeddings is enough (no audio, no downloads)
        import pandas as pd
        for name in args.dataset:
            f = Path(cfg["results_dir"]) / "embeddings" / name / "meta.csv"
            if f.exists():
                m = pd.read_csv(f)
                metas[name] = (m, sorted(m["fold"].unique().tolist()))
    if ({"data", "embed"} & set(stages)) or ("eval" in stages and len(metas) < len(args.dataset)):
        from src.datasets import load_dataset, load_demand
        for name in args.dataset:
            if name in metas:
                continue
            ds = load_dataset(cfg, name)
            if args.smoke:
                ds = subset(ds, 2 if name == "esc50" else 3)
            loaded[name] = ds
        if "data" in stages:
            load_demand(cfg, list(cfg["demand"]["test_envs"]) + list(cfg["demand"]["aug_envs"]))
    if "embed" in stages:
        from src.embed_stage import run_embed
        record_environment(cfg, device)
        for name, ds in loaded.items():
            run_embed(cfg, ds, device)
    if "eval" in stages:
        from src.evaluate import run_eval
        metas.update({n: (ds.meta, ds.folds) for n, ds in loaded.items()})
        run_eval(cfg, metas)
    if "report" in stages:
        from src.report import run_report
        run_report(cfg, args.dataset)
    Path(cfg["results_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(cfg["results_dir"]) / "last_run.json").write_text(json.dumps(
        {"stages": stages, "datasets": args.dataset, "minutes": round((time.time() - t0) / 60, 1)}))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {cfg['results_dir']}/")


if __name__ == "__main__":
    main()
