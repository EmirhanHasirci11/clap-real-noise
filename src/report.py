"""All tables and figures of the report, from the files written by the eval stage.

    results/runs_<ds>.csv, stress_<ds>.csv, resources_methods_<ds>.csv, predictions_<ds>.npz,
    resources_encoder.json  ->  results/RESULTS.md, results/tables/*.csv, results/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import realnoise as rn

LABEL = {
    "zero-shot": "Zero-shot (text only)",
    "knn-clean": "Audio cache, clean", "knn-white": "Audio cache, +white", "knn-real": "Audio cache, +real",
    "lp-clean": "Audio probe, clean", "lp-white": "Audio probe, +white", "lp-real": "Audio probe, +real",
    "tip-clean": "Tip-Adapter, clean (reference)", "tip-white": "Tip-Adapter, +white", "tip-real": "Tip-Adapter, +real",
    "ens-clean": "Fixed fusion, clean", "ens-white": "Fixed fusion, +white", "ens-real": "Fixed fusion, +real",
    "naf-white": "Noise-aware fusion, +white", "naf-real": "Noise-aware fusion, +real (proposed)",
}
MAIN = ["zero-shot", "tip-clean", "knn-real", "lp-real", "tip-real", "ens-real", "naf-real"]
ALL = ["zero-shot", "knn-clean", "lp-clean", "tip-clean", "ens-clean", "knn-white", "lp-white", "tip-white",
       "ens-white", "naf-white", "knn-real", "lp-real", "tip-real", "ens-real", "naf-real"]
COLOR = {"zero-shot": "#1f77b4", "tip-clean": "#ff7f0e", "knn-real": "#8c564b", "lp-real": "#d62728",
         "tip-real": "#17becf", "ens-real": "#9467bd", "naf-real": "#2ca02c"}
# (method, compared with, what the difference measures)
ABLATIONS = [
    ("naf-real", "tip-clean", "proposed system vs reference system"),
    ("naf-real", "zero-shot", "adding K audio examples to the text classifier"),
    ("ens-real", "lp-real", "adding the text modality to the audio probe"),
    ("ens-real", "knn-real", "adding the text modality, vs audio-only cache"),
    ("naf-real", "ens-real", "noise-aware weight vs fixed weight (proposed component)"),
    ("ens-real", "ens-clean", "noisy support copies (real) vs none"),
    ("naf-real", "naf-white", "real-noise copies vs white-noise copies"),
    ("naf-real", "tip-real", "probe fusion vs Tip-Adapter cache on the same data"),
]
STRESS_LABEL = {"label_noise": "30% wrong support labels (conflicting)",
                "missing_classes": "30% of classes without examples (missing)",
                "wrong_prompts": "30% of prompts name another class (conflicting)"}


def groups(cfg) -> dict[str, list[str]]:
    snrs = cfg["noise"]["test_snrs_db"]
    envs = cfg["demand"]["test_envs"]
    g = {"clean": ["clean"],
         "white": [rn.condition_name("white", s) for s in snrs] if cfg["noise"].get("white_test", True) else [],
         "real": [rn.condition_name(e, s) for e in envs for s in snrs],
         "real_0dB": [rn.condition_name(e, 0) for e in envs] if 0 in snrs else []}
    for m in rn.missing_conditions(cfg):
        g[m] = [m]
    for e in envs:
        g[e] = [rn.condition_name(e, s) for s in snrs]
    return {k: v for k, v in g.items() if v}


def per_run(runs: pd.DataFrame, cfg, shots=None, seeds=None) -> pd.DataFrame:
    """One row per (fold, seed, k, method) with the mean accuracy (%) of each condition group."""
    seeds = seeds or cfg["fewshot"]["seeds"]
    shots = shots or cfg["fewshot"]["shots"]
    zs = runs[runs.method == "zero-shot"]
    if (zs.seed == -1).any() or (zs.k == 0).any():
        zs = pd.concat([zs.assign(seed=s, k=k) for s in seeds for k in shots])
    r = pd.concat([runs[runs.method != "zero-shot"], zs])
    keys = ["test_fold", "seed", "k", "method"] + (["stress"] if "stress" in r else [])
    out = []
    for name, conds in groups(cfg).items():
        out.append((r[r.condition.isin(conds)].groupby(keys)["acc"].mean() * 100).rename(name))
    return pd.concat(out, axis=1).reset_index()


def tcrit(n: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, n - 1))
    except Exception:
        return 1.96


def paired(pr, a, b, col, k) -> dict:
    x = pr[(pr.method == a) & (pr.k == k)].set_index(["test_fold", "seed"])[col]
    y = pr[(pr.method == b) & (pr.k == k)].set_index(["test_fold", "seed"])[col]
    d = (x - y).dropna()
    n = len(d)
    h = tcrit(n) * d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return dict(method=a, vs=b, k=k, group=col, diff=float(d.mean()), ci_low=float(d.mean() - h),
                ci_high=float(d.mean() + h), better=int((d > 0).sum()), worse=int((d < 0).sum()), n=n)


def fmt(m, sd):
    return f"{m:.1f}" if (sd is None or np.isnan(sd)) else f"{m:.1f} ± {sd:.1f}"


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r.values) + " |")
    return "\n".join(lines)


def summary_table(pr, methods, cols, k):
    s = pr[pr.k == k]
    rows = []
    for m in methods:
        sm = s[s.method == m]
        if sm.empty:
            continue
        rows.append({"method": LABEL.get(m, m), **{c: fmt(sm[c].mean(), sm[c].std(ddof=1)) for c in cols if c in sm}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_snr(runs, cfg, ds, path):
    plt = _plt()
    snrs, envs, shots = cfg["noise"]["test_snrs_db"], cfg["demand"]["test_envs"], cfg["fewshot"]["shots"]
    fig, axes = plt.subplots(1, len(shots), figsize=(4.6 * len(shots), 3.8), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), shots):
        for m in ["zero-shot", "tip-clean", "lp-real", "ens-real", "naf-real"]:
            sub = runs[(runs.method == m) & ((runs.k == k) | (runs.method == "zero-shot"))]
            ys, es = [], []
            for cl in [["clean"]] + [[rn.condition_name(e, s) for e in envs] for s in snrs]:
                per = sub[sub.condition.isin(cl)].groupby(["test_fold", "seed"])["acc"].mean() * 100
                ys.append(per.mean())
                es.append(per.std(ddof=1) if len(per) > 1 else 0)
            ax.errorbar(range(len(ys)), ys, yerr=es, marker="o", ms=4, capsize=3, label=LABEL[m], color=COLOR[m])
        ax.set_xticks(range(len(snrs) + 1), ["clean"] + [f"{s} dB" for s in snrs])
        ax.set_title(f"K = {k}")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel(f"{ds}: accuracy under unseen real noise (%)")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_k(pr, cfg, ds, path):
    plt = _plt()
    shots = cfg["fewshot"]["shots"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m in ["zero-shot", "tip-clean", "knn-real", "lp-real", "ens-real", "naf-real"]:
        g = pr[pr.method == m].groupby("k")["real"]
        ax.errorbar(range(len(shots)), [g.mean().get(k, np.nan) for k in shots],
                    yerr=[g.std(ddof=1).get(k, 0) for k in shots], marker="o", ms=4, capsize=3,
                    label=LABEL[m], color=COLOR[m])
    ax.set_xticks(range(len(shots)), [str(k) for k in shots])
    ax.set_xlabel("support clips per class (K)")
    ax.set_ylabel("accuracy under real noise (%)")
    ax.set_title(f"{ds}: text only, audio only and fused")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_stress(spr, pr, ds, path, k):
    plt = _plt()
    methods = ["zero-shot", "lp-real", "tip-real", "ens-real", "naf-real"]
    kinds = ["none"] + [s for s in STRESS_LABEL if s in set(spr.stress)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = []
        for s in kinds:
            src = pr[(pr.k == k) & (pr.method == m)] if s == "none" else spr[(spr.k == k) & (spr.method == m) & (spr.stress == s)]
            vals.append(src["real"].mean() if not src.empty else np.nan)
        ax.bar(np.arange(len(kinds)) + i * width - 0.4 + width / 2, vals, width, label=LABEL[m], color=COLOR[m])
    ax.set_xticks(range(len(kinds)), ["no stress"] + ["wrong labels", "missing classes", "wrong prompts"][: len(kinds) - 1])
    ax.set_ylabel("accuracy under real noise (%)")
    ax.set_title(f"{ds}, K = {k}: unreliable support or prompts")
    ax.set_ylim(40, 100)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_estimator(preds, cfg, ds, path):
    plt = _plt()
    conds = list(preds["conditions"])
    z = preds["diag__z"]
    snrs = cfg["noise"]["test_snrs_db"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    srcs = (["white"] if cfg["noise"].get("white_test", True) else []) + list(cfg["demand"]["test_envs"])
    for s in srcs:
        ys = [np.nanmean(z[conds.index("clean")])] + [np.nanmean(z[conds.index(rn.condition_name(s, v))]) for v in snrs]
        ax.plot(range(len(ys)), ys, marker="o", ms=4, label=s)
    ax.set_xticks(range(len(snrs) + 1), ["clean"] + [f"{v} dB" for v in snrs])
    ax.set_ylabel("estimated noisiness n(x)")
    ax.set_title(f"{ds}: noise estimator on test conditions")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- failure analysis

def failure_analysis(preds, meta_classes, cfg, ds) -> tuple[list[str], dict]:
    conds = list(preds["conditions"])
    y = preds["labels"]
    env0 = [rn.condition_name(e, 0) for e in cfg["demand"]["test_envs"] if rn.condition_name(e, 0) in conds]
    out, tables = [], {}
    p_naf, p_zs, p_lp = preds["pred__naf-real"], preds["pred__zero-shot"], preds["pred__lp-real"]
    ok = p_naf[0] >= 0
    # per class: clean vs real 0 dB, proposed method
    rows = []
    for c in range(len(meta_classes)):
        m = (y == c) & ok
        if not m.any():
            continue
        clean = np.mean(p_naf[conds.index("clean"), m] == c) * 100
        noisy = np.mean([np.mean(p_naf[conds.index(e), m] == c) for e in env0]) * 100 if env0 else np.nan
        rows.append(dict(cls=meta_classes[c], clean=clean, real_0dB=noisy, drop=clean - noisy))
    pc = pd.DataFrame(rows).sort_values("real_0dB")
    tables["per_class"] = pc
    out += ["**Hardest classes at 0 dB real noise (proposed, K = %s, seed 0):**" % preds["k"], "",
            md_table(pc.head(8).rename(columns={"cls": "class"})), ""]
    # confusions at 0 dB
    conf = {}
    for e in env0:
        pr_ = p_naf[conds.index(e)]
        for t, p in zip(y[ok], pr_[ok]):
            if t != p:
                conf[(meta_classes[t], meta_classes[p])] = conf.get((meta_classes[t], meta_classes[p]), 0) + 1
    cf = pd.DataFrame([dict(true=a, predicted=b, count=n) for (a, b), n in conf.items()])
    if not cf.empty:
        cf = cf.sort_values("count", ascending=False)
        tables["confusions"] = cf
        tot = len(env0) * ok.sum()
        top_pred = cf.groupby("predicted")["count"].sum().sort_values(ascending=False)
        out += ["**Most frequent confusions at 0 dB real noise:**", "", md_table(cf.head(8)), "",
                f"Share of all 0 dB errors that go to the 3 most predicted wrong classes "
                f"({', '.join(top_pred.index[:3])}): {100 * top_pred.iloc[:3].sum() / max(cf['count'].sum(), 1):.0f}% "
                f"(error rate {100 * cf['count'].sum() / tot:.1f}%).", ""]
    # complementarity of the two modalities
    rows = []
    for name, cl in [("clean", ["clean"]), ("real 0 dB", env0)] + [(m, [m]) for m in rn.missing_conditions(cfg)]:
        if not cl:
            continue
        idx = [conds.index(c) for c in cl]
        zs_ok = np.concatenate([p_zs[i, ok] == y[ok] for i in idx])
        lp_ok = np.concatenate([p_lp[i, ok] == y[ok] for i in idx])
        nf_ok = np.concatenate([p_naf[i, ok] == y[ok] for i in idx])
        rows.append(dict(condition=name, both_right=100 * np.mean(zs_ok & lp_ok), only_text=100 * np.mean(zs_ok & ~lp_ok),
                         only_audio=100 * np.mean(~zs_ok & lp_ok), both_wrong=100 * np.mean(~zs_ok & ~lp_ok),
                         fused_right=100 * np.mean(nf_ok), oracle=100 * np.mean(zs_ok | lp_ok),
                         fused_right_when_one_right=100 * np.mean(nf_ok[zs_ok ^ lp_ok]) if (zs_ok ^ lp_ok).any() else np.nan))
    cm = pd.DataFrame(rows)
    tables["complementarity"] = cm
    out += ["**Which modality is right (% of test clips; text = zero-shot, audio = probe +real):**", "",
            md_table(cm), "",
            "`oracle` = accuracy if the better modality were known for every clip; "
            "`fused_right_when_one_right` = how often the proposed fusion picks the right one when the two disagree.", ""]
    # noise estimator calibration
    z, w = preds["diag__z"], preds["diag__w"]
    rows = [dict(condition=c, noisiness=float(np.nanmean(z[i])), text_weight=float(1 - np.nanmean(w[i])))
            for i, c in enumerate(conds)]
    tables["estimator"] = pd.DataFrame(rows)
    return out, tables


# ---------------------------------------------------------------- main

def run_report(cfg, dataset_names: list[str]):
    out = Path(cfg["results_dir"])
    figs, tabs = out / "figures", out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    envs = cfg["demand"]["test_envs"]
    md = ["# Results", "",
          "Accuracy in %, mean ± sd over (test fold, seed) runs. Columns: `clean`; `white` = synthetic white noise; "
          f"`real` = average over the DEMAND test environments ({', '.join(envs)}) at {cfg['noise']['test_snrs_db']} dB, "
          "never used to build support copies or to choose any setting; `real_0dB` = the same at 0 dB; "
          "`drop50` / `trunc1s` = incomplete recordings (half of the 100 ms frames lost / only the first second).", ""]
    enc = out / "resources_encoder.json"
    for ds in dataset_names:
        f = out / f"runs_{ds}.csv"
        if not f.exists():
            print(f"[report] skipping {ds}: {f} not found")
            continue
        runs = pd.read_csv(f)
        pr = per_run(runs, cfg)
        pr.insert(0, "dataset", ds)
        pr.to_csv(tabs / f"per_run_{ds}.csv", index=False)
        cols = [c for c in ["clean", "white", "real", "real_0dB"] + rn.missing_conditions(cfg) if c in pr]
        md += [f"## {ds}", "", "### 1. Main results: reference, unimodal and fused systems", ""]
        for k in cfg["fewshot"]["shots"]:
            t = summary_table(pr, MAIN, cols, k)
            t.to_csv(tabs / f"main_{ds}_k{k}.csv", index=False)
            md += [f"**K = {k}**", "", md_table(t), ""]
        full = pd.concat([summary_table(pr, ALL, cols, k).assign(K=k) for k in cfg["fewshot"]["shots"]])
        full.to_csv(tabs / f"all_methods_{ds}.csv", index=False)
        md += [f"All {len(ALL)} methods: `tables/all_methods_{ds}.csv`.", "", f"![](figures/snr_{ds}.png)", "",
               f"![](figures/k_{ds}.png)", ""]
        fig_snr(runs, cfg, ds, figs / f"snr_{ds}.png")
        fig_k(pr, cfg, ds, figs / f"k_{ds}.png")

        md += ["### 2. Ablations (paired differences, points, 95% t-interval, runs better / all)", ""]
        ab = pd.DataFrame([dict(**paired(pr, a, b, col, k), meaning=why) for k in cfg["fewshot"]["shots"]
                           for a, b, why in ABLATIONS if {a, b} <= set(pr.method) for col in ["clean", "real", "real_0dB"]
                           if col in pr])
        ab.to_csv(tabs / f"ablations_{ds}.csv", index=False)
        for k in cfg["fewshot"]["shots"]:
            rows = []
            for m, v, why in ABLATIONS:
                sub = ab[(ab.k == k) & (ab.method == m) & (ab.vs == v)].set_index("group")
                if sub.empty:
                    continue
                r = {"comparison": f"{LABEL.get(m, m)} vs {LABEL.get(v, v)}", "measures": why}
                for col in ["clean", "real", "real_0dB"]:
                    if col in sub.index:
                        x = sub.loc[col]
                        r[col] = f"{x['diff']:+.2f} [{x.ci_low:+.2f}, {x.ci_high:+.2f}] {x.better}/{x.n}"
                rows.append(r)
            md += [f"**K = {k}**", "", md_table(pd.DataFrame(rows)), ""]

        md += ["### 3. Unreliable inputs", "",
               "Corrupted audio: columns `real`, `white` above. Missing audio content: columns `drop50`, `trunc1s` above. "
               "Unreliable support or prompts (re-run with the perturbation, same folds and seeds):", ""]
        sf = out / f"stress_{ds}.csv"
        if sf.exists():
            st = pd.read_csv(sf)
            spr = per_run(st, cfg, shots=cfg["stress"]["shots"], seeds=cfg["stress"]["seeds"])
            spr.to_csv(tabs / f"stress_per_run_{ds}.csv", index=False)
            rows = []
            for k in cfg["stress"]["shots"]:
                for m in ["zero-shot", "tip-clean", "lp-real", "tip-real", "ens-real", "naf-real"]:
                    r = {"K": k, "method": LABEL[m]}
                    base = pr[(pr.k == k) & (pr.method == m)]
                    r["no stress"] = fmt(base["real"].mean(), base["real"].std(ddof=1))
                    for s in STRESS_LABEL:
                        x = spr[(spr.k == k) & (spr.method == m) & (spr.stress == s)]
                        r[STRESS_LABEL[s]] = fmt(x["real"].mean(), x["real"].std(ddof=1)) if not x.empty else "-"
                    rows.append(r)
            stt = pd.DataFrame(rows)
            stt.to_csv(tabs / f"stress_{ds}.csv", index=False)
            md += ["Accuracy under real noise (`real` column):", "", md_table(stt), ""]
            for k in cfg["stress"]["shots"]:
                fig_stress(spr, pr, ds, figs / f"stress_{ds}_k{k}.png", k)
                md += [f"![](figures/stress_{ds}_k{k}.png)", ""]

        md += ["### 4. Quality and resources", ""]
        rm = out / f"resources_methods_{ds}.csv"
        if rm.exists():
            r = pd.read_csv(rm)
            r = r[r.method.isin(MAIN)].groupby(["method", "k"])[["tune_s", "score_ms_per_clip", "stored_values"]].mean().reset_index()
            q = pr.groupby(["method", "k"])["real"].mean().reset_index()
            r = r.merge(q, on=["method", "k"], how="left").rename(columns={"real": "acc_real"})
            r["order"] = r.method.map(MAIN.index)
            r = r.sort_values(["k", "order"]).drop(columns="order")
            r["score_us_per_clip"] = r.pop("score_ms_per_clip") * 1000
            r["stored_values"] = r["stored_values"].astype(int)
            r["method"] = r.method.map(lambda m: LABEL.get(m, m))
            r = r[["k", "method", "acc_real", "tune_s", "score_us_per_clip", "stored_values"]]
            r.to_csv(tabs / f"resources_{ds}.csv", index=False)
            md += ["Adapter cost on top of the CLAP encoder (embeddings given; tuning includes the validation search):", "",
                   md_table(r), ""]

        pf = out / f"predictions_{ds}.npz"
        if pf.exists():
            preds = dict(np.load(pf, allow_pickle=False))
            classes = classes_of(cfg, ds, preds)
            fa, ftabs = failure_analysis(preds, classes, cfg, ds)
            for name, t in ftabs.items():
                t.to_csv(tabs / f"failure_{name}_{ds}.csv", index=False)
            fig_estimator(preds, cfg, ds, figs / f"estimator_{ds}.png")
            md += ["### 5. Failure analysis", ""] + fa + [
                "Noise estimator and resulting text weight per test condition: "
                f"`tables/failure_estimator_{ds}.csv`.", "", f"![](figures/estimator_{ds}.png)", ""]
    if enc.exists():
        md += ["## CLAP audio encoder (shared by all methods)", "", "```", enc.read_text(), "```", ""]
    (out / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[report] wrote {out / 'RESULTS.md'}")


def classes_of(cfg, ds, preds):
    n = int(preds["labels"].max()) + 1
    d = Path(cfg["results_dir"]) / f"classes_{ds}.json"
    if d.exists():
        return json.loads(d.read_text())
    return [str(i) for i in range(n)]
