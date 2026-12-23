"""CPU-only end-to-end test of this project, without the CLAP model or real datasets.

    python -m tests.test_synthetic

It builds a tiny fake UrbanSound8K (wav files + metadata), a fake ESC-50 dataset, fake DEMAND zips
and fake research embeddings, replaces CLAP by a deterministic random projection, and runs the
embed -> eval -> report stages. It checks file outputs and a few invariants of the noise code.
"""
import shutil
import sys
import tempfile
import types
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

SR = 48000


class FakeCLAP:
    """Embeds audio by a fixed random projection of its log-spectrum (similar sounds -> similar vectors)."""

    def __init__(self, classes_seed=0):
        rng = np.random.default_rng(classes_seed)
        self.P = rng.standard_normal((257, 512)).astype(np.float32)

    def get_audio_embedding_from_data(self, x, use_tensor=False):
        x = np.asarray(x, dtype=np.float32)
        assert x.ndim == 2
        frames = x[:, : (x.shape[1] // 512) * 512].reshape(len(x), -1, 512)
        spec = np.log1p(np.abs(np.fft.rfft(frames, axis=-1)).mean(axis=1))
        e = spec @ self.P
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    def get_text_embedding(self, prompts):
        e = np.stack([np.random.default_rng(abs(hash(p)) % 2**32).standard_normal(512) for p in prompts])
        return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)


@contextmanager
def fake_torch():
    if "torch" in sys.modules:
        yield
        return
    m = types.ModuleType("torch")

    @contextmanager
    def no_grad():
        yield
    m.no_grad = no_grad
    m.Tensor = type("Tensor", (), {})  # checked by scipy/sklearn array-API helpers
    m.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None, manual_seed_all=lambda s: None)
    m.manual_seed = lambda s: None
    m.version = types.SimpleNamespace(cuda=None)
    sys.modules["torch"] = m
    try:
        yield
    finally:
        sys.modules.pop("torch", None)


def tone(freq, n, rng, sr):
    t = np.arange(n) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t) + 0.02 * rng.standard_normal(n)).astype(np.float32)


def make_us8k(root: Path, rng):
    classes = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
               "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"]
    rows = []
    for fold in range(1, 11):
        (root / "audio" / f"fold{fold}").mkdir(parents=True, exist_ok=True)
        for c, name in enumerate(classes):
            for j in range(3):
                fn = f"{c}-{fold}-{j}.wav"
                sr = [22050, 44100, 48000][j]
                dur = [0.7, 2.5, 4.0][j]
                sf.write(root / "audio" / f"fold{fold}" / fn, tone(200 + 300 * c, int(sr * dur), rng, sr), sr)
                rows.append(dict(slice_file_name=fn, fsID=1, start=0.0, end=dur, salience=1, fold=fold,
                                 classID=c, **{"class": name}))
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "metadata" / "UrbanSound8K.csv", index=False)


def make_demand(data_dir: Path, envs, rng):
    d = data_dir / "DEMAND"
    d.mkdir(parents=True, exist_ok=True)
    for i, env in enumerate(envs):
        tmp = d / f"{env}_tmp.wav"
        sf.write(tmp, (0.1 * rng.standard_normal(SR * 12) * (1 + i)).astype(np.float32), SR, subtype="PCM_16")
        with zipfile.ZipFile(d / f"{env}_48k.zip", "w") as zf:
            zf.write(tmp, f"{env}/ch01.wav")
            zf.writestr(f"{env}/ch02.wav", b"unused")
        tmp.unlink()


def make_esc50(cfg, rng):
    from src.datasets import Dataset

    n_cls = 50
    rows = [dict(filename=f"{f}-{c}-{i}.wav", fold=f, label=c, class_name=f"class {c}")
            for c in range(n_cls) for f in range(1, 6) for i in range(2)]
    meta = pd.DataFrame(rows).sort_values("filename").reset_index(drop=True)
    waves = np.stack([tone(100 + 120 * c, SR * 5, rng, SR) for c in meta["label"]])
    classes = [f"class {c}" for c in range(n_cls)]
    return Dataset("esc50", meta, classes, [1, 2, 3, 4, 5], waves, np.full(len(meta), SR * 5))


def test_noise_code():
    from src import noise as nz
    from src import realnoise as rn

    rng = np.random.default_rng(0)
    clean = 0.2 * tone(440, SR, rng, SR)  # quiet enough that the mixture never clips
    rec = rng.standard_normal(SR * 3).astype(np.float32)
    for snr in [20, 5, 0]:
        y = rn.test_mix("us8k", 3, "DKITCHEN", snr, clean, {"DKITCHEN": rec})
        got = 10 * np.log10(np.mean(clean ** 2) / np.mean((y - clean) ** 2))
        assert abs(got - snr) < 0.05, (snr, got)
    a = rn.test_mix("us8k", 3, "DKITCHEN", 5, clean, {"DKITCHEN": rec})
    b = rn.test_mix("us8k", 3, "DKITCHEN", 5, clean, {"DKITCHEN": rec})
    assert np.array_equal(a, b), "noise must be deterministic"
    assert np.array_equal(rn.test_mix("esc50", 7, "white", 10, clean, {}), nz.test_condition(7, "white", 10, clean))
    y1, s1 = rn.aug_white("esc50", 7, clean, (0, 20))
    y2, s2 = nz.augmentation(7, "white", (0, 20), clean)
    assert s1 == s2 and np.array_equal(y1, y2), "ESC-50 white copies must equal the research project's"
    d = rn.missing_mix("us8k", 1, "drop50", np.ones(SR, np.float32), SR)
    assert 0.2 < (d == 0).mean() < 0.8
    t = rn.missing_mix("us8k", 1, "trunc1s", np.arange(3 * SR, dtype=np.float32), SR)
    assert len(t) == 3 * SR and t[SR] == 0
    p = rn.repeat_pad(np.arange(1, 4, dtype=np.float32), 10)
    assert p.tolist() == [1, 2, 3, 1, 2, 3, 1, 2, 3, 0]


def test_methods():
    from src import methods as mt
    from src.evaluate import perturb

    rng = np.random.default_rng(0)
    # back-off: classes without support get the zero-shot probability mass
    from sklearn.linear_model import LogisticRegression
    X = rng.standard_normal((40, 8))
    y = np.repeat([0, 1], 20)
    clf = LogisticRegression().fit(X, y)
    lz = mt.log_softmax(rng.standard_normal((5, 4)))
    lp = mt.probe_logp(clf, X[:5], 4, lz)
    assert np.allclose(np.exp(lp).sum(1), 1, atol=1e-6) and (np.exp(lp)[:, 2:] > 0).all()
    # noise estimator ranks clean below noisy
    c = rng.standard_normal((200, 8))
    n = c + rng.standard_normal((200, 8)) * 2
    snr = rng.uniform(0, 20, 200)
    est = mt.NoiseEstimator().fit(c, n + (20 - snr)[:, None] * 0.1, snr)
    assert est.noisiness(c).mean() < est.noisiness(n + 2).mean()
    # naf with w_clean == w_noisy equals fixed fusion
    lz, lp = mt.log_softmax(rng.standard_normal((6, 3))), mt.log_softmax(rng.standard_normal((6, 3)))
    assert np.allclose(mt.fuse(lz, lp, mt.naf_weight(rng.random(6), 0.7, 0.7)), mt.fuse(lz, lp, 0.7))
    # perturbations
    sup, ys, T = np.arange(20), np.repeat(np.arange(10), 2), rng.standard_normal((10, 4))
    s2, y2, T2 = perturb("missing_classes", 0.3, sup, ys, T, 10, np.random.default_rng(1))
    assert len(np.unique(y2)) == 7 and np.array_equal(T2, T)
    s2, y2, T2 = perturb("wrong_prompts", 0.3, sup, ys, T, 10, np.random.default_rng(1))
    assert (np.abs(T2 - T).sum(1) > 0).sum() == 3 and np.array_equal(y2, ys)
    s2, y2, T2 = perturb("label_noise", 0.3, sup, ys, T, 10, np.random.default_rng(1))
    assert 0 < (y2 != ys).sum() < 20


def test_pipeline():
    from src import embed_stage as embed_stage
    from src.datasets import load_dataset, load_demand
    from src.evaluate import run_eval
    from src.report import run_report
    from src.embed import save_emb

    tmp = Path(tempfile.mkdtemp())
    try:
        cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
        cfg["data_dir"] = str(tmp / "data")
        cfg["results_dir"] = str(tmp / "results")
        cfg["research_embeddings_dir"] = str(tmp / "research" / "embeddings")
        cfg["demand"]["test_envs"] = ["DKITCHEN", "STRAFFIC"]
        cfg["demand"]["aug_envs"] = ["DLIVING", "TBUS"]
        cfg["noise"]["test_snrs_db"] = [10, 0]
        cfg["fewshot"]["shots"] = [1, 2]
        cfg["fewshot"]["seeds"] = [0, 1]
        cfg["fewshot"]["save_predictions_k"] = 2
        cfg["stress"]["shots"] = [2]
        cfg["stress"]["seeds"] = [0]
        cfg["resources"]["latency_clips"] = 5
        rng = np.random.default_rng(0)
        make_us8k(Path(cfg["data_dir"]) / "UrbanSound8K", rng)
        make_demand(Path(cfg["data_dir"]), cfg["demand"]["test_envs"] + cfg["demand"]["aug_envs"], rng)

        us = load_dataset(cfg, "us8k")
        assert len(us.meta) == 300 and us.classes[1] == "car horn"
        assert us.lengths.max() == 4 * SR and abs(us.lengths.min() - 0.7 * SR) < 50, (us.lengths.min(), us.lengths.max())
        dem = load_demand(cfg, cfg["demand"]["test_envs"])
        assert len(dem["DKITCHEN"]) == SR * 12

        esc = make_esc50(cfg, rng)
        fake = FakeCLAP()
        # research embeddings for ESC-50: these must be copied, not recomputed
        ck = cfg["main_checkpoint"]
        marker = np.full((len(esc.meta), 512), 0.0, dtype=np.float32)
        marker[:, 0] = 1.0
        for name in ["clean", "aug", "white_10dB", "white_0dB"]:
            save_emb(Path(cfg["research_embeddings_dir"]) / f"{ck}__{name}.npz", marker)

        embed_stage.load_model = lambda cfg_, name, device: (fake, Path(__file__))
        with fake_torch():
            embed_stage.run_embed(cfg, us, "cpu")
            embed_stage.run_embed(cfg, esc, "cpu")
        d = embed_stage.emb_dir_for(cfg, "esc50")
        assert np.load(d / f"{ck}__clean.npz")["emb"][0, 0] == 1.0, "ESC-50 clean should be copied"
        assert np.load(d / f"{ck}__DKITCHEN_0dB.npz")["emb"][0, 0] != 1.0, "real noise must be embedded"
        envs = np.load(embed_stage.emb_dir_for(cfg, "us8k") / f"{ck}__aug-real.npz", allow_pickle=False)["env"]
        assert set(envs) <= set(cfg["demand"]["aug_envs"]), "support copies must use augmentation envs only"

        # ESC-50 copies are constant vectors in this test; replace them by real fake embeddings
        for name in ["clean", "aug-white", "white_10dB", "white_0dB"]:
            (d / f"{ck}__{name}.npz").unlink()
        shutil.rmtree(Path(cfg["research_embeddings_dir"]))
        with fake_torch():
            embed_stage.run_embed(cfg, esc, "cpu")

        run_eval(cfg, {"esc50": (esc.meta, esc.folds), "us8k": (us.meta, us.folds)})
        run_report(cfg, ["esc50", "us8k"])
        out = Path(cfg["results_dir"])
        for f in ["runs_esc50.csv", "runs_us8k.csv", "stress_us8k.csv", "resources_methods_esc50.csv",
                  "predictions_us8k.npz", "resources_encoder.json", "RESULTS.md", "tables/ablations_us8k.csv",
                  "tables/stress_esc50.csv", "tables/failure_complementarity_us8k.csv",
                  "figures/snr_us8k.png", "figures/k_esc50.png", "figures/stress_us8k_k2.png",
                  "figures/estimator_esc50.png"]:
            assert (out / f).exists(), f
        runs = pd.read_csv(out / "runs_us8k.csv")
        from src.evaluate import method_names
        want = set(method_names(cfg["fewshot"]["variants"]))
        assert set(runs.method) == want, set(runs.method) ^ want
        assert runs.acc.between(0, 1).all()
        assert set(runs.condition) >= {"clean", "DKITCHEN_0dB", "drop50", "trunc1s"}
        naf = runs[runs.method == "naf-real"]
        assert naf.w_clean.between(0, 1).all() and naf.w_noisy.between(0, 1).all()
        st = pd.read_csv(out / "stress_us8k.csv")
        assert set(st.stress) == {"label_noise", "missing_classes", "wrong_prompts"}
        p = np.load(out / "predictions_us8k.npz")
        assert (p["pred__naf-real"] >= 0).all() and np.isfinite(p["diag__z"]).all()
        print("pipeline OK:", out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_noise_code()
    test_methods()
    test_pipeline()
    print("all tests passed")
