"""Interactive demo (Gradio).

    pip install -r requirements-demo.txt
    python demo/app.py                    # opens http://127.0.0.1:7860 in the browser

Tab 1, ESC-50 under noise: pick a test clip, make it incomplete (lost frames / cut after 1 s) and/or add white,
pink or real (DEMAND) noise at any SNR, and compare text-only, audio-only, the reference system and the
proposed noise-aware fusion. Support clips (K per class) come from other folds; every setting is chosen on the
validation fold with the same code as the experiments (src/evaluate.py).

Tab 2, Teach your own sounds: name 2-4 sounds and upload 1-5 recordings of each, then test a new recording.
Giving a sound a misleading name shows what happens when the text evidence is wrong.

Needs the ESC-50 embeddings (results/embeddings/esc50, made by `python run.py --dataset esc50`), the ESC-50
waveform cache (esc50_48k.npy) and the CLAP checkpoint. DEMAND environments are used if run.py downloaded them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fewshot as fs  # noqa: E402
from src import methods as mt  # noqa: E402
from src import noise as nz  # noqa: E402
from src import realnoise as rn  # noqa: E402
from src.datasets import demand_file, load_esc50, resolve_paths, val_fold  # noqa: E402
from src.embed import load_emb, load_model  # noqa: E402
from src.evaluate import fit_estimators, fit_variant, score_variant  # noqa: E402

SR = 48000
MAX_SECONDS = 10
TITLES = ["Text only (zero-shot)", "Audio only (probe)", "Reference (Tip-Adapter, clean)", "Proposed (noise-aware fusion)"]


# ---------------------------------------------------------------- helpers

class Embedder:
    def __init__(self, model):
        self.model = model

    def audio(self, x: np.ndarray) -> np.ndarray:
        """One clip of any length (first 10 s used) -> (512,) embedding."""
        import torch

        x = np.asarray(x, dtype=np.float32)[: MAX_SECONDS * SR]
        if len(x) < SR // 10:
            x = np.pad(x, (0, SR // 10 - len(x)))
        with torch.no_grad():
            return np.asarray(self.model.get_audio_embedding_from_data(x[None], use_tensor=False), dtype=np.float32)[0]

    def text(self, prompts: list[str]) -> np.ndarray:
        import torch

        with torch.no_grad():
            return np.asarray(self.model.get_text_embedding(prompts), dtype=np.float32)


def degrade(x: np.ndarray, missing: str, source: str, snr_db: float, demand: dict, seed: int = 0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if missing != "none":
        x = rn.missing_mix("esc50", seed, missing, x, SR)
    if source == "none":
        return x
    rng = np.random.default_rng([4242, seed, int(round(snr_db * 10)) + 1000])
    if source in ("white", "pink"):
        noise = nz.colored_noise(source, len(x), rng)
    else:
        noise = rn.demand_segment(demand[source], len(x), rng)
    return nz.mix_at_snr(x, noise, snr_db)


def as_label(scores: np.ndarray, classes: list[str], top: int = 5) -> dict:
    p = mt.softmax_np(scores[None] if scores.ndim == 1 else scores)[0]
    order = np.argsort(-p)[:top]
    return {classes[i]: float(p[i]) for i in order}


def result_table(classes, true, panels, z, w_text, cond):
    lines = []
    for title, s in panels:
        pred = classes[int(np.argmax(s))]
        mark = "" if true is None else (" ✅" if pred == true else " ❌")
        lines.append(f"| {title} | {pred}{mark} |")
    head = (f"**True class: {true}**, " if true else "") + cond
    return (f"{head}\n\nEstimated noisiness n(x) = **{z:.2f}** (0 = clean, 1 = 0 dB or worse); "
            f"weight on the text evidence 1 - w(x) = **{w_text:.2f}**\n\n| Method | Prediction |\n|---|---|\n"
            + "\n".join(lines))


# ---------------------------------------------------------------- ESC-50 tab

class ESC50Demo:
    def __init__(self, cfg, emb: Embedder):
        self.cfg, self.emb = cfg, emb
        ds = self.ds = load_esc50(cfg)
        self.classes = ds.classes
        labels, folds = ds.meta["label"].to_numpy(), ds.meta["fold"].to_numpy()
        E, AUG, SNR, self.variant = self._load_embeddings()
        fc, dc = cfg["fewshot"], cfg["demo"]
        self.scale = fc["zs_logit_scale"]
        self.T = emb.text([cfg["template"].format(c) for c in self.classes])
        f = dc["test_fold"]
        v = val_fold(f, ds.folds)
        pool = [p for p in ds.folds if p not in (f, v)]
        va = np.where(folds == v)[0]
        pool_idx = np.where(np.isin(folds, pool))[0]
        est = fit_estimators([self.variant], pool_idx, E, AUG, SNR, fc.get("noise_estimator_alpha", 1.0))
        sup = fs.sample_support(labels, folds, pool, dc["k"], np.random.default_rng([cfg["seed"], 0, f, dc["k"]]))
        n = len(self.classes)
        self.m_clean = fit_variant("clean", sup, labels[sup], self.T, va, labels, E, AUG, None, fc, 0, n)
        self.m = fit_variant(self.variant, sup, labels[sup], self.T, va, labels, E, AUG, est[self.variant], fc, 0, n)
        self.test_idx = np.where(folds == f)[0]
        self.choices = [f"{self.classes[labels[i]]}  |  {ds.meta['filename'][i]}" for i in self.test_idx]
        wc, wn = self.m["naf_w"]
        self.settings = (f"K = {dc['k']} examples per class from folds {pool} (+ {self.variant}-noise copies); "
                         f"test fold {f}; every setting chosen on fold {v}. Proposed: audio weight w = {wc} on clean input "
                         f"rising to {wn} on very noisy input; fixed fusion would use w = {self.m['w']}.")

    def _load_embeddings(self):
        ck = self.cfg["main_checkpoint"]
        d = Path(self.cfg["results_dir"]) / "embeddings" / "esc50"
        if not (d / f"{ck}__clean.npz").exists():
            raise FileNotFoundError(f"{d} has no embeddings: run `python run.py --stage all --dataset esc50` first.")
        E = {"clean": load_emb(d / f"{ck}__clean.npz")}
        AUG, SNR = {}, {}
        for v in ("real", "white"):
            p = d / f"{ck}__aug-{v}.npz"
            if p.exists():
                z = np.load(p)
                AUG[v], SNR[v] = z["emb"].astype(np.float32), z["snr_db"].astype(np.float32)
        variant = "real" if "real" in AUG else "white"
        return E, AUG, SNR, variant

    def run(self, choice, missing, source, snr, demand):
        i = int(self.test_idx[self.choices.index(choice)])
        x = degrade(self.ds.clip(i), missing, source, snr, demand, seed=i)
        A = self.emb.audio(x)[None]
        n = len(self.classes)
        sc = score_variant(self.m, A, n, self.scale)
        sc.update(score_variant(self.m_clean, A, n, self.scale))
        v = self.variant
        panels = [(TITLES[0], fs.zs_logits(A, self.T, self.scale)[0]), (TITLES[1], sc[f"lp-{v}"][0]),
                  (TITLES[2], sc["tip-clean"][0]), (TITLES[3], sc[f"naf-{v}"][0])]
        table_rows = panels[:3] + [("Fixed fusion (ablation)", sc[f"ens-{v}"][0])] + panels[3:]
        true = self.classes[int(self.ds.meta["label"][i])]
        parts = ([] if missing == "none" else [{"drop50": "half of the frames lost", "trunc1s": "cut after 1 s"}[missing]]) + \
                ([] if source == "none" else [f"{source} noise at {snr:g} dB SNR"])
        md = result_table(self.classes, true, table_rows, float(sc["_z"][0]), float(1 - sc["_w"][0]),
                          ", ".join(parts) or "clean audio")
        return (SR, x), md, *[as_label(s, self.classes) for _, s in panels]


# ---------------------------------------------------------------- "teach your own sounds" tab

def load_audio_file(path) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=SR, mono=True)
    return y[: MAX_SECONDS * SR].astype(np.float32)


def own_sounds(cfg, emb: Embedder, names, files, test_path, missing, source, snr, demand_aug, demand):
    dc, scale = cfg["demo"], cfg["fewshot"]["zs_logit_scale"]
    classes, examples = [], []
    for n, fl in zip(names, files):
        if n and n.strip() and fl:
            classes.append(n.strip())
            examples.append([load_audio_file(f if isinstance(f, str) else f.name) for f in fl])
    if len(classes) < 2:
        raise ValueError("Give at least two sounds a name and at least one example file.")
    if not test_path:
        raise ValueError("Upload or record a test sound.")
    rng = np.random.default_rng(7)
    lo, hi = cfg["noise"]["aug_snr_range_db"]
    envs = sorted(demand_aug)
    kc, yc, kn, yn, sn = [], [], [], [], []
    for c, xs in enumerate(examples):
        for x in xs:
            kc.append(emb.audio(x)), yc.append(c)
            for _ in range(dc["own_copies"]):  # noisy copies: real noise if available, else white noise
                s = float(rng.uniform(lo, hi))
                noise = (rn.demand_segment(demand_aug[envs[int(rng.integers(len(envs)))]], len(x), rng) if envs
                         else nz.colored_noise("white", len(x), rng))
                kn.append(emb.audio(nz.mix_at_snr(x, noise, s))), yn.append(c), sn.append(s)
    kc, yc, kn, yn, sn = np.stack(kc), np.array(yc), np.stack(kn), np.array(yn), np.array(sn)
    X, yy = np.concatenate([kc, kn]), np.concatenate([yc, yn])
    T = emb.text([cfg["template"].format(c) for c in classes])
    clf = fs.fit_lp(X, yy, dc["own_C"], 0)
    est = mt.NoiseEstimator(cfg["fewshot"].get("noise_estimator_alpha", 1.0)).fit(kc, kn, sn)
    x = degrade(load_audio_file(test_path), missing, source, snr, demand, seed=1)
    A = emb.audio(x)[None]
    n = len(classes)
    zs = fs.zs_logits(A, T, scale)
    lz = mt.log_softmax(zs)
    lp = mt.probe_logp(clf, A, n)
    z = est.noisiness(A)
    w = mt.naf_weight(z, dc["own_w_clean"], dc["own_w_noisy"])
    panels = [(TITLES[0], zs[0]), (TITLES[1], lp[0]),
              (TITLES[2], fs.tip_logits(A, kc, yc, n, dc["own_alpha"], dc["own_beta"], zs)[0]),
              (TITLES[3], mt.fuse(lz, lp, w)[0])]
    md = result_table(classes, None, panels, float(z[0]), float(1 - w[0]),
                      f"{len(classes)} sounds, {len(kc)} examples (+{dc['own_copies']} noisy copies each)")
    return (SR, x), md, *[as_label(s, classes) for _, s in panels]


# ---------------------------------------------------------------- UI

def build_ui(cfg, emb: Embedder, esc: ESC50Demo | None, demand: dict, demand_aug: dict):
    import gradio as gr

    sources = ["none", "white", "pink"] + sorted(demand)
    missing = ["none", "drop50", "trunc1s"]
    with gr.Blocks(title="CLAP under unreliable audio") as ui:
        gr.Markdown("# Few-shot sound recognition under real noise\n"
                    "Text evidence (CLAP zero-shot) and audio evidence (a probe on a few examples and their noisy "
                    "copies) are fused; the proposed method moves weight from text to audio as the input gets noisier.")
        if esc is not None:
            with gr.Tab("ESC-50 under noise"):
                with gr.Row():
                    clip = gr.Dropdown(esc.choices, value=esc.choices[0], label="Test clip", scale=3)
                    miss = gr.Dropdown(missing, value="none", label="Incomplete recording")
                    src = gr.Dropdown(sources, value=sources[3] if len(sources) > 3 else "white", label="Noise")
                    snr = gr.Slider(-5, 30, value=0, step=1, label="SNR (dB), lower = louder noise")
                btn = gr.Button("Classify", variant="primary")
                audio = gr.Audio(label="What the model hears", type="numpy")
                md = gr.Markdown()
                with gr.Row():
                    labels = [gr.Label(num_top_classes=3, label=t) for t in TITLES]
                gr.Markdown(f"<small>{esc.settings}</small>")
                btn.click(lambda c, m, s, n: esc.run(c, m, s, n, demand), [clip, miss, src, snr], [audio, md, *labels])
        with gr.Tab("Teach your own sounds"):
            gr.Markdown("Name 2-4 sounds and upload 1-5 short recordings of each (wav/mp3; phone recordings work). "
                        "Then test a new recording. Try a misleading name to see what happens when the text is wrong.")
            names, files = [], []
            with gr.Row():
                for j in range(4):
                    with gr.Column(min_width=200):
                        names.append(gr.Textbox(label=f"Sound {j + 1} name", placeholder="e.g. door bell"))
                        files.append(gr.File(file_count="multiple", file_types=["audio"], label="Examples", height=150))
            with gr.Row():
                test = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Test sound")
                with gr.Column():
                    miss2 = gr.Dropdown(missing, value="none", label="Incomplete recording")
                    src2 = gr.Dropdown(sources, value="none", label="Noise")
                    snr2 = gr.Slider(-5, 30, value=5, step=1, label="SNR (dB)")
            btn2 = gr.Button("Classify", variant="primary")
            audio2 = gr.Audio(label="What the model hears", type="numpy")
            md2 = gr.Markdown()
            with gr.Row():
                labels2 = [gr.Label(num_top_classes=3, label=t) for t in TITLES]

            def run_own(*args):
                try:
                    return own_sounds(cfg, emb, args[0:4], args[4:8], args[8], args[9], args[10], args[11],
                                      demand_aug, demand)
                except ValueError as err:
                    raise gr.Error(str(err))
            btn2.click(run_own, [*names, *files, test, miss2, src2, snr2], [audio2, md2, *labels2])
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-esc50", action="store_true", help="only the 'teach your own sounds' tab")
    ap.add_argument("--fake-model", action="store_true", help=argparse.SUPPRESS)  # UI test without CLAP
    args = ap.parse_args()

    import os
    os.chdir(ROOT)
    cfg = resolve_paths(yaml.safe_load(open(args.config, encoding="utf-8")))
    if args.fake_model:
        from tests.test_synthetic import FakeCLAP, fake_torch
        fake_ctx = fake_torch()  # keep a reference so the fake module stays installed
        fake_ctx.__enter__()
        model = FakeCLAP()
    else:
        device = args.device
        if device is None:
            import torch
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model, _ = load_model(cfg, cfg["main_checkpoint"], device)
    emb = Embedder(model)

    def load_envs(envs):
        return {e: np.load(demand_file(cfg, e), mmap_mode="r") for e in envs if demand_file(cfg, e).exists()}
    demand, demand_aug = load_envs(cfg["demand"]["test_envs"]), load_envs(cfg["demand"]["aug_envs"])
    esc = None if args.no_esc50 else ESC50Demo(cfg, emb)
    build_ui(cfg, emb, esc, demand, demand_aug).launch(server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
