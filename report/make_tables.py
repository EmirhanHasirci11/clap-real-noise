"""LaTeX tables of the report from results/*.csv.   Run from the repository root:  python -m report.make_tables"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.report import paired, per_run

R, G = Path("results"), Path("report/generated")
NAME = {"zero-shot": "Text only: zero-shot", "tip-clean": "Reference: Tip-Adapter, clean", "knn-real": "Audio only: cache, +noisy",
        "lp-real": "Audio only: probe, +noisy", "tip-real": "Tip-Adapter, +noisy", "ens-real": "Fusion, fixed weight, +noisy",
        "naf-real": "Fusion, noise-aware, +noisy", "ens-clean": "Fusion, fixed weight, clean", "naf-white": "Fusion, noise-aware, +white"}
MAIN = ["zero-shot", "tip-clean", "knn-real", "lp-real", "tip-real", "ens-real", "naf-real"]
DS = {"esc50": "ESC-50", "us8k": "UrbanSound8K"}


def write(name, spec, head, body):
    (G / name).write_text("\\begin{tabular}{" + spec + "}\n\\toprule\n" + head + "\\\\\n\\midrule\n" + "\n".join(body) +
                          "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def d(p, sig=True):
    s = f"{p['diff']:+.2f} [{p['ci_low']:+.2f}, {p['ci_high']:+.2f}]"
    s = s.replace("-", "$-$").replace("+", "$+$")
    return "\\textbf{" + s + "}" if p["ci_low"] > 0 or p["ci_high"] < 0 else s


def main():
    G.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
    PR, SP = {}, {}
    for ds in DS:
        PR[ds] = per_run(pd.read_csv(R / f"runs_{ds}.csv"), cfg)
        SP[ds] = per_run(pd.read_csv(R / f"stress_{ds}.csv"), cfg, shots=cfg["stress"]["shots"], seeds=cfg["stress"]["seeds"])
        pr = PR[ds]
        body = []
        for m in MAIN:
            c = [NAME[m]]
            for k in (1, 4, 16):
                x = pr[(pr.k == k) & (pr.method == m)]
                for g in ("clean", "real", "real_0dB"):
                    best = pr[(pr.k == k) & pr.method.isin(MAIN)].groupby("method")[g].mean().round(1).max()
                    v = f"{x[g].mean():.1f}"
                    c.append("\\textbf{" + v + "}" if round(x[g].mean(), 1) == best else v)
            body.append(" & ".join(c) + " \\\\")
        write(f"main_{ds}.tex", "@{}l*{3}{ccc}@{}",
              "& \\multicolumn{3}{c}{$K=1$} & \\multicolumn{3}{c}{$K=4$} & \\multicolumn{3}{c}{$K=16$} \\\\\n"
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\nSystem & " + " & ".join(["clean & real & 0\\,dB"] * 3), body)

    pairs = [("naf-real", "tip-clean", "Full system vs reference"), ("ens-real", "lp-real", "Add text to audio probe"),
             ("naf-real", "zero-shot", "Add audio examples to text"), ("ens-real", "ens-clean", "Add noisy copies of examples"),
             ("naf-real", "naf-white", "Real vs white noise in copies"), ("naf-real", "tip-real", "Probe fusion vs cache, same data"),
             ("naf-real", "ens-real", "Noise-aware vs fixed weight")]
    body = []
    for a, b, lab in pairs:
        for i, k in enumerate((1, 4, 16)):
            body.append(" & ".join([lab if i == 0 else "", str(k)] + [d(paired(PR[ds], a, b, g, k)) for ds in DS for g in ("clean", "real")]) + " \\\\")
        body.append("\\addlinespace[2pt]")
    write("ablation.tex", "@{}lccccc@{}", "& & \\multicolumn{2}{c}{ESC-50 (15 runs)} & \\multicolumn{2}{c}{UrbanSound8K (30 runs)} \\\\\n"
          "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nComparison & $K$ & clean & real noise & clean & real noise", body[:-1])

    body = []
    for ds in DS:
        for k in (4, 16):
            for m in ["zero-shot", "tip-clean", "lp-real", "tip-real", "ens-real", "naf-real"]:
                x, s = PR[ds], SP[ds]
                v = [x[(x.k == k) & (x.method == m)].real.mean()] + [s[(s.k == k) & (s.method == m) & (s.stress == t)].real.mean()
                                                                   for t in ("label_noise", "missing_classes", "wrong_prompts")]
                body.append(" & ".join([DS[ds] if (k == 4 and m == "zero-shot") else "", str(k) if m == "zero-shot" else "", NAME[m]] +
                                       [f"{q:.1f}" for q in v]) + " \\\\")
            body.append("\\addlinespace[2pt]")
    write("stress.tex", "@{}lllcccc@{}", "Dataset & $K$ & System & none & wrong labels & missing classes & wrong names", body[:-1])

    body = []
    for ds in DS:
        for m in ["zero-shot", "tip-clean", "lp-real", "tip-real", "ens-real", "naf-real"]:
            x = PR[ds]
            c = [DS[ds] if m == "zero-shot" else "", NAME[m]]
            for k in (4, 16):
                y = x[(x.k == k) & (x.method == m)]
                c += [f"{y[g].mean():.1f}" for g in ("white", "drop50", "trunc1s")]
            body.append(" & ".join(c) + " \\\\")
        body.append("\\addlinespace[2pt]")
    write("audio_missing.tex", "@{}ll*{2}{ccc}@{}", "& & \\multicolumn{3}{c}{$K=4$} & \\multicolumn{3}{c}{$K=16$} \\\\\n"
          "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\nDataset & System & white & drop50 & trunc1s & white & drop50 & trunc1s", body[:-1])

    body = []
    for ds in DS:
        c = pd.read_csv(R / "tables" / f"control_{ds}.csv")
        for i, r in c[c.group == "real"].reset_index(drop=True).iterrows():
            vals = [f"{r[m]:.1f}" for m in ["ens", "ens-fine", "naf-shuf", "naf", "oracle-w"]]
            t = [str(r[f"naf-minus-{b}"]).rsplit(" ", 1)[0].replace("-", "$-$").replace("+", "$+$") for b in ("ens-fine", "naf-shuf")]
            body.append(" & ".join([DS[ds] if i == 0 else "", str(r.k)] + vals + t) + " \\\\")
        body.append("\\addlinespace[2pt]")
    write("control.tex", "@{}lcccccccc@{}", "& & fixed & fixed & noise-aware, & noise- & best fixed & noise-aware & noise-aware \\\\\n"
          "Dataset & $K$ & (0.1) & (0.01) & shuffled & aware & (on test) & $-$ fixed (0.01) & $-$ shuffled", body[:-1])

    body = []
    r = {ds: pd.read_csv(R / f"resources_methods_{ds}.csv") for ds in DS}
    for m in ["zero-shot", "tip-clean", "lp-real", "tip-real", "ens-real", "naf-real"]:
        c = [NAME[m]]
        for ds in DS:
            for k in (4, 16):
                x = r[ds][(r[ds].method == m) & (r[ds].k == k)].iloc[0]
                c += [f"{x.tune_s:.2f}", f"{x.stored_values * 4 / 1024:.0f}"]
        body.append(" & ".join(c) + " \\\\")
    write("resources.tex", "@{}l*{4}{rr}@{}", "& \\multicolumn{4}{c}{ESC-50} & \\multicolumn{4}{c}{UrbanSound8K} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\n"
          "& \\multicolumn{2}{c}{$K=4$} & \\multicolumn{2}{c}{$K=16$} & \\multicolumn{2}{c}{$K=4$} & \\multicolumn{2}{c}{$K=16$} \\\\\n"
          "System & s & kB & s & kB & s & kB & s & kB", body)

    # example clips (seed 0, K = 4) used in the demonstration section
    p = np.load(R / "predictions_esc50.npz")
    cn, cond, fn = json.load(open(R / "classes_esc50.json")), list(p["conditions"]), list(p["filenames"])
    body = []
    for f, c, lab in [("1-103995-A-30.wav", "clean", "clean"), ("1-40730-A-1.wav", "drop50", "half of frames lost"),
                      ("1-67230-A-29.wav", "trunc1s", "cut after 1\\,s"), ("1-11687-A-47.wav", "trunc1s", "cut after 1\\,s")]:
        i, j = fn.index(f), cond.index(c)
        t = cn[p["labels"][i]]
        cells = [("\\textcolor{ok}{" if cn[p[f"pred__{m}"][j, i]] == t else "\\textcolor{bad}{") + cn[p[f"pred__{m}"][j, i]] + "}"
                 for m in ("zero-shot", "lp-real", "tip-clean", "naf-real")]
        body.append(" & ".join([f"\\texttt{{{f[:-4]}}}", t, lab] + cells) + " \\\\")
    write("examples.tex", "@{}lllllll@{}", "Clip & True class & Input & Text only & Audio only & Reference & Full system", body)


if __name__ == "__main__":
    main()
