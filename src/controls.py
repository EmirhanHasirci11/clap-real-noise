"""Control for the proposed component: does the per-clip noise estimate explain the gain of noise-aware fusion?

Noise-aware fusion (naf) differs from fixed fusion (ens) in two ways: its weight follows the estimate n(x), and
two tuned end points give it more possible weights than the 0.1 grid of ens. This script separates them.
All variants share the same support clips, probe and validation data ("real" copies), as in src/evaluate.py:

    ens        fixed weight, 0.1 grid (as in the main results)
    naf        noise-aware weight (as in the main results)
    ens-fine   fixed weight, 0.01 grid                      -> same weight resolution, no noise estimate
    naf-shuf   naf with n(x) shuffled across the test clips -> same weights, wrong clip
    oracle-w   best fixed weight chosen on the TEST clips of each condition (upper bound, not a usable system)

    python -m src.controls            # CPU, saved embeddings only -> results/tables/control_<ds>.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import fewshot as fs
from . import methods as mt
from . import realnoise as rn
from .datasets import val_fold
from .embed import load_emb
from .report import tcrit

FINE = [round(w, 2) for w in np.linspace(0, 1, 101)]


def run(cfg, ds: str) -> pd.DataFrame:
    fc = cfg["fewshot"]
    d = Path(cfg["results_dir"]) / "embeddings" / ds
    ck = cfg["main_checkpoint"]
    meta = pd.read_csv(d / "meta.csv")
    y, folds = meta["label"].to_numpy(), meta["fold"].to_numpy()
    fold_list = sorted(set(folds.tolist()))
    T = load_emb(d / f"{ck}__text.npz")[0]
    conds = ["clean"] + [rn.condition_name(e, s) for e in cfg["demand"]["test_envs"] for s in cfg["noise"]["test_snrs_db"]]
    E = {c: load_emb(d / f"{ck}__{c}.npz") for c in conds}
    z = np.load(d / f"{ck}__aug-real.npz")
    aug, snr = z["emb"].astype(np.float32), z["snr_db"]
    n, scale, rows = len(T), fc["zs_logit_scale"], []
    for f in fold_list:
        v = val_fold(f, fold_list)
        pool = [p for p in fold_list if p not in (f, v)]
        te, va = np.where(folds == f)[0], np.where(folds == v)[0]
        pi = np.where(np.isin(folds, pool))[0]
        est = mt.NoiseEstimator(fc["noise_estimator_alpha"]).fit(E["clean"][pi], aug[pi], snr[pi])
        vA, vy = np.concatenate([E["clean"][va], aug[va]]), np.concatenate([y[va], y[va]])
        lz_v = mt.text_logp(vA, T, scale)
        test = {c: (mt.text_logp(E[c][te], T, scale), est.noisiness(E[c][te])) for c in conds}
        for seed in fc["seeds"]:
            for k in fc["shots"]:
                sup = fs.sample_support(y, folds, pool, k, np.random.default_rng([cfg["seed"], seed, f, k]))
                X, yy = np.concatenate([E["clean"][sup], aug[sup]]), np.concatenate([y[sup], y[sup]])
                clf, _, _ = fs.tune_lp(X, yy, vA, vy, fc["lp_C"], seed)
                lp_v = mt.probe_logp(clf, vA, n, lz_v)
                w, _ = mt.tune_fixed(lz_v, lp_v, vy, fc["fusion_weight"])
                wf, _ = mt.tune_fixed(lz_v, lp_v, vy, FINE)
                nw, _ = mt.tune_naf(lz_v, lp_v, est.noisiness(vA), vy, fc["fusion_weight"])
                for c in conds:
                    lz, zc = test[c]
                    lp = mt.probe_logp(clf, E[c][te], n, lz)
                    perm = np.random.default_rng([31, seed, f, k]).permutation(len(te))
                    acc = lambda ww: fs.accuracy(mt.fuse(lz, lp, ww), y[te])
                    res = {"ens": acc(w), "naf": acc(mt.naf_weight(zc, *nw)), "ens-fine": acc(wf),
                           "naf-shuf": acc(mt.naf_weight(zc[perm], *nw)), "oracle-w": max(acc(q) for q in FINE[::5])}
                    for m, a in res.items():
                        rows.append(dict(dataset=ds, test_fold=f, seed=seed, k=k, condition=c, method=m, acc=100 * a,
                                         w=w, w_fine=wf, w_clean=nw[0], w_noisy=nw[1]))
        print(f"  [{ds}] fold {f} done", flush=True)
    return pd.DataFrame(rows)


def summarise(r: pd.DataFrame) -> pd.DataFrame:
    r = r.assign(group=np.where(r.condition == "clean", "clean", "real"))
    r = pd.concat([r, r[r.condition.str.endswith("_0dB")].assign(group="real_0dB")])
    p = r.groupby(["k", "group", "test_fold", "seed", "method"]).acc.mean().unstack()
    out = []
    for (k, g), x in p.groupby(level=["k", "group"]):
        row = dict(k=k, group=g, **{m: x[m].mean() for m in ["ens", "ens-fine", "naf-shuf", "naf", "oracle-w"]})
        for b in ["ens", "ens-fine", "naf-shuf"]:
            q = x["naf"] - x[b]
            h = tcrit(len(q)) * q.std(ddof=1) / np.sqrt(len(q))
            row[f"naf-minus-{b}"] = f"{q.mean():+.2f} [{q.mean() - h:+.2f}, {q.mean() + h:+.2f}] {(q > 0).sum()}/{len(q)}"
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
    out = Path(cfg["results_dir"]) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for ds in sys.argv[1:] or ["esc50", "us8k"]:
        r = run(cfg, ds)
        r.to_csv(out / f"control_runs_{ds}.csv", index=False)
        s = summarise(r)
        s.to_csv(out / f"control_{ds}.csv", index=False)
        print(s.round(2).to_string(index=False))
