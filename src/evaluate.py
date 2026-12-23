"""Few-shot experiments on saved embeddings (CPU; minutes per dataset).

For every test fold, seed and K (support clips per class), and for each support variant
v in {clean, white, real} (clean clips only / + white-noise copies / + real-noise copies):

  zero-shot   text only: class prompts, no examples                               (reference, text side)
  knn-v       audio only: cache of support clips, no text                          (unimodal, audio side)
  lp-v        audio only: logistic-regression probe on the support clips          (unimodal, audio side)
  tip-v       Tip-Adapter: zero-shot + cache vote (tip-clean is the reference system)
  ens-v       fixed-weight fusion of zero-shot and probe
  naf-v       noise-aware fusion (proposed, methods.py); not for v = clean (no noisy copies to learn from)

Every tuned method chooses its hyper-parameters on the validation fold (clean validation clips + the same clips
with the variant's augmentation). Test noise is never used for any choice.

Stress tests (unreliable evidence other than noise) re-run the methods of one variant with corrupted support
labels, classes without examples, or prompts that name the wrong class.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import fewshot as fs
from . import methods as mt
from . import realnoise as rn
from .datasets import val_fold
from .embed import load_emb
from .embed_stage import emb_dir_for

PRED_METHODS = ["zero-shot", "tip-clean", "lp-real", "tip-real", "ens-real", "naf-real"]
STRESS_TYPES = ["label_noise", "missing_classes", "wrong_prompts"]


def method_names(variants) -> list[str]:
    out = ["zero-shot"]
    for v in variants:
        out += [f"knn-{v}", f"lp-{v}", f"tip-{v}", f"ens-{v}"] + ([f"naf-{v}"] if v != "clean" else [])
    return out


def conditions(cfg) -> list[str]:
    return ["clean"] + [c for c, _, _ in rn.test_conditions(cfg)] + rn.missing_conditions(cfg)


def load_embeddings(cfg, dataset: str):
    d = emb_dir_for(cfg, dataset)
    ck = cfg["main_checkpoint"]
    T = load_emb(d / f"{ck}__text.npz")[0]
    E = {c: load_emb(d / f"{ck}__{c}.npz") for c in conditions(cfg)}
    AUG, SNR = {}, {}
    for v in ("white", "real"):
        z = np.load(d / f"{ck}__aug-{v}.npz")
        AUG[v], SNR[v] = z["emb"].astype(np.float32), z["snr_db"].astype(np.float32)
    return T, E, AUG, SNR


# ---------------------------------------------------------------- fitting one variant

def fit_variant(v, sup, ys, T, val_idx, labels, E, AUG, est, fcfg, seed, n_cls):
    """Tune every method of support variant v. Returns a dict with the fitted pieces and timings."""
    scale = fcfg["zs_logit_scale"]
    if v == "clean":
        X, yy = E["clean"][sup], ys
        vA, vy = E["clean"][val_idx], labels[val_idx]
    else:
        X, yy = np.concatenate([E["clean"][sup], AUG[v][sup]]), np.concatenate([ys, ys])
        vA = np.concatenate([E["clean"][val_idx], AUG[v][val_idx]])
        vy = np.concatenate([labels[val_idx], labels[val_idx]])
    m = {"v": v, "X": X, "yy": yy, "T": T, "tune_s": {}, "val_acc": {}}

    t0 = time.perf_counter()
    m["knn_beta"], m["val_acc"]["knn"] = mt.tune_knn(vA, vy, X, yy, n_cls, fcfg["tip_beta"])
    m["tune_s"]["knn"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    a, b, m["val_acc"]["tip"] = fs.tune_tip(vA, vy, X, yy, T, n_cls, scale, fcfg["tip_alpha"], fcfg["tip_beta"])
    m["tip_ab"] = (a, b)
    m["tune_s"]["tip"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    m["clf"], m["C"], m["val_acc"]["lp"] = fs.tune_lp(X, yy, vA, vy, fcfg["lp_C"], seed)
    m["tune_s"]["lp"] = time.perf_counter() - t0

    lz_v = mt.text_logp(vA, T, scale)
    lp_v = mt.probe_logp(m["clf"], vA, n_cls, lz_v)
    t0 = time.perf_counter()
    m["w"], m["val_acc"]["ens"] = mt.tune_fixed(lz_v, lp_v, vy, fcfg["fusion_weight"])
    m["tune_s"]["ens"] = m["tune_s"]["lp"] + time.perf_counter() - t0

    if v != "clean":
        t0 = time.perf_counter()
        m["est"] = est
        m["naf_w"], m["val_acc"]["naf"] = mt.tune_naf(lz_v, lp_v, est.noisiness(vA), vy, fcfg["fusion_weight"])
        m["tune_s"]["naf"] = m["tune_s"]["lp"] + time.perf_counter() - t0 + est.fit_s
    return m


def score_variant(m, A, n_cls, scale) -> dict:
    """Scores of all methods of one fitted variant for embeddings A (one pass, shared pieces)."""
    v, T = m["v"], m["T"]
    zs = fs.zs_logits(A, T, scale)
    lz = mt.log_softmax(zs)
    out = {f"knn-{v}": mt.knn_logits(A, m["X"], m["yy"], n_cls, m["knn_beta"]),
           f"lp-{v}": mt.probe_logp(m["clf"], A, n_cls),
           f"tip-{v}": fs.tip_logits(A, m["X"], m["yy"], n_cls, *m["tip_ab"], zs)}
    lp = mt.probe_logp(m["clf"], A, n_cls, lz)
    out[f"ens-{v}"] = mt.fuse(lz, lp, m["w"])
    if "naf_w" in m:
        z = m["est"].noisiness(A)
        out[f"naf-{v}"] = mt.fuse(lz, lp, mt.naf_weight(z, *m["naf_w"]))
        out["_z"], out["_w"] = z, mt.naf_weight(z, *m["naf_w"])
    return out


def params_of(m, method) -> dict:
    kind = method.split("-")[0]
    p = {"val_acc": m["val_acc"].get(kind), "tune_s": m["tune_s"].get(kind)}
    if kind == "knn":
        p["beta"] = m["knn_beta"]
    elif kind == "tip":
        p["alpha"], p["beta"] = m["tip_ab"]
    elif kind == "lp":
        p["C"] = m["C"]
    elif kind == "ens":
        p["C"], p["weight"] = m["C"], m["w"]
    elif kind == "naf":
        p["C"], p["w_clean"], p["w_noisy"] = m["C"], *m["naf_w"]
    return p


def fit_estimators(variants, pool_idx, E, AUG, SNR, alpha):
    """Noise estimator per augmented variant, from unlabeled clips of the support folds (never test or val)."""
    est = {}
    for v in variants:
        if v == "clean":
            continue
        t0 = time.perf_counter()
        e = mt.NoiseEstimator(alpha).fit(E["clean"][pool_idx], AUG[v][pool_idx], SNR[v][pool_idx])
        e.fit_s = time.perf_counter() - t0
        est[v] = e
    return est


# ---------------------------------------------------------------- stress perturbations

def perturb(kind, frac, sup, ys, T, n_cls, rng):
    ys, T = ys.copy(), T.copy()
    if kind == "label_noise":
        flip = rng.random(len(ys)) < frac
        ys[flip] = (ys[flip] + rng.integers(1, n_cls, flip.sum())) % n_cls
    elif kind == "missing_classes":
        keep_cls = rng.permutation(n_cls)[: n_cls - int(round(n_cls * frac))]
        keep = np.isin(ys, keep_cls)
        sup, ys = sup[keep], ys[keep]
    elif kind == "wrong_prompts":
        idx = rng.permutation(n_cls)[: max(2, int(round(n_cls * frac)))]
        T[idx] = T[np.roll(idx, 1)]
    return sup, ys, T


# ---------------------------------------------------------------- main loop

def run_dataset(cfg, ds_name: str, meta: pd.DataFrame, fold_list: list[int]):
    fcfg, scfg = cfg["fewshot"], cfg.get("stress", {})
    T0, E, AUG, SNR = load_embeddings(cfg, ds_name)
    labels, folds = meta["label"].to_numpy(), meta["fold"].to_numpy()
    n_cls, scale = T0.shape[0], fcfg["zs_logit_scale"]
    variants = fcfg.get("variants", ["clean", "white", "real"])
    conds = list(E)
    save_k = fcfg.get("save_predictions_k")
    rows, timing = [], []
    preds = {m: np.full((len(conds), len(labels)), -1, dtype=np.int16) for m in PRED_METHODS}
    diag = {k: np.full((len(conds), len(labels)), np.nan, dtype=np.float32) for k in ("z", "w")}

    def evaluate(f, seed, k, fitted, T, te, stress="none", collect=False):
        for cond in conds:
            A = E[cond][te]
            zs = fs.zs_logits(A, T, scale)
            scores = {"zero-shot": zs}
            for m in fitted:
                scores.update(score_variant(m, A, n_cls, scale))
            ci = conds.index(cond)
            for name, s in scores.items():
                if name.startswith("_"):
                    continue
                pred = s.argmax(1)
                p = {} if name == "zero-shot" else params_of(next(m for m in fitted if name.endswith(m["v"])), name)
                rows.append(dict(dataset=ds_name, stress=stress, test_fold=f, seed=seed, k=k, method=name,
                                 condition=cond, acc=float(np.mean(pred == labels[te])), **p))
                if collect and name in preds:
                    preds[name][ci, te] = pred
            if collect:
                real = next((m for m in fitted if m["v"] == "real"), None)
                if real is not None:
                    z = real["est"].noisiness(A)
                    diag["z"][ci, te] = z
                    diag["w"][ci, te] = mt.naf_weight(z, *real["naf_w"])

    for f in fold_list:
        v_fold = val_fold(f, fold_list)
        pool = [p for p in fold_list if p not in (f, v_fold)]
        te, va = np.where(folds == f)[0], np.where(folds == v_fold)[0]
        pool_idx = np.where(np.isin(folds, pool))[0]
        est = fit_estimators(variants, pool_idx, E, AUG, SNR, fcfg.get("noise_estimator_alpha", 1.0))

        for seed in fcfg["seeds"]:
            for k in fcfg["shots"]:
                sup = fs.sample_support(labels, folds, pool, k, np.random.default_rng([cfg["seed"], seed, f, k]))
                ys = labels[sup]
                fitted = [fit_variant(v, sup, ys, T0, va, labels, E, AUG, est.get(v), fcfg, seed, n_cls)
                          for v in variants]
                evaluate(f, seed, k, fitted, T0, te, collect=(seed == 0 and k == save_k))
                if seed == fcfg["seeds"][0] and f == fold_list[0]:
                    timing += timing_rows(ds_name, k, fitted, E["clean"][te], T0, n_cls, scale)

                if k in scfg.get("shots", []) and seed in scfg.get("seeds", []):
                    for si, kind in enumerate(STRESS_TYPES):
                        frac = scfg.get(kind, 0)
                        if not frac:
                            continue
                        rng = np.random.default_rng([77, seed, f, k, si])
                        s_sup, s_ys, s_T = perturb(kind, frac, sup, ys, T0, n_cls, rng)
                        v = scfg.get("variant", "real")
                        m = fit_variant(v, s_sup, s_ys, s_T, va, labels, E, AUG, est.get(v), fcfg, seed, n_cls)
                        tip_c = fit_variant("clean", s_sup, s_ys, s_T, va, labels, E, AUG, None, fcfg, seed, n_cls)
                        evaluate_stress(rows, ds_name, kind, f, seed, k, [tip_c, m], s_T, te, E, conds,
                                        labels, n_cls, scale)
            print(f"  [{ds_name}] fold {f} seed {seed} done")

    pred_out = dict(conditions=np.array(conds), labels=labels, folds=folds, k=save_k,
                    **{f"pred__{m}": a for m, a in preds.items()}, **{f"diag__{k}": a for k, a in diag.items()})
    return pd.DataFrame(rows), pd.DataFrame(timing), pred_out


def evaluate_stress(rows, ds_name, kind, f, seed, k, fitted, T, te, E, conds, labels, n_cls, scale):
    keep = {"zero-shot", "tip-clean"} | {f"{p}-{fitted[1]['v']}" for p in ("lp", "tip", "ens", "naf")}
    for cond in conds:
        A = E[cond][te]
        scores = {"zero-shot": fs.zs_logits(A, T, scale)}
        for m in fitted:
            scores.update(score_variant(m, A, n_cls, scale))
        for name, s in scores.items():
            if name in keep:
                rows.append(dict(dataset=ds_name, stress=kind, test_fold=f, seed=seed, k=k, method=name,
                                 condition=cond, acc=float(np.mean(s.argmax(1) == labels[te]))))


def timing_rows(ds_name, k, fitted, A, T, n_cls, scale):
    """Tuning time and per-clip scoring time of every method (embeddings given), plus model size."""
    out = []
    t0 = time.perf_counter()
    fs.zs_logits(A, T, scale).argmax(1)
    out.append(dict(dataset=ds_name, k=k, method="zero-shot", tune_s=0.0,
                    score_ms_per_clip=1000 * (time.perf_counter() - t0) / len(A), stored_values=T.size))
    for m in fitted:
        for _ in range(2):  # second pass is timed (warm caches)
            t0 = time.perf_counter()
            sc = score_variant(m, A, n_cls, scale)
            dt = time.perf_counter() - t0
        n_methods = len([s for s in sc if not s.startswith("_")])
        size = {"knn": m["X"].size, "tip": m["X"].size + T.size, "lp": m["clf"].coef_.size + m["clf"].intercept_.size}
        size["ens"] = size["lp"] + T.size
        size["naf"] = size["ens"] + (m["est"].model.coef_.size + 1 if "est" in m else 0)
        for name in sc:
            if name.startswith("_"):
                continue
            kind = name.split("-")[0]
            out.append(dict(dataset=ds_name, k=k, method=name, tune_s=m["tune_s"].get(kind, 0.0),
                            score_ms_per_clip=1000 * dt / len(A) / n_methods, stored_values=size[kind]))
    return out


def run_eval(cfg, datasets: dict):
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, (meta, fold_list) in datasets.items():
        print(f"[eval] {name}")
        t0 = time.time()
        runs, timing, preds = run_dataset(cfg, name, meta, fold_list)
        runs[runs.stress == "none"].drop(columns="stress").to_csv(out / f"runs_{name}.csv", index=False)
        runs[runs.stress != "none"].to_csv(out / f"stress_{name}.csv", index=False)
        timing.to_csv(out / f"resources_methods_{name}.csv", index=False)
        classes = meta.drop_duplicates("label").sort_values("label")["class_name"].tolist()
        (out / f"classes_{name}.json").write_text(json.dumps(classes))
        np.savez_compressed(out / f"predictions_{name}.npz", filenames=meta["filename"].to_numpy().astype(str), **preds)
        print(f"[eval] {name}: {(time.time() - t0) / 60:.1f} min")
