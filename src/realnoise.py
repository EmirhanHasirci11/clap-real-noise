"""Real (DEMAND) and white background noise for test clips and for support-set augmentation.

Every corruption is a deterministic function of (dataset, clip index, condition), so all methods
see exactly the same noisy audio. Test and augmentation noise never share a recording: test
clips use `demand.test_envs`, support copies use `demand.aug_envs` (or synthetic white noise).
"""
from __future__ import annotations

import numpy as np

from . import noise as nz

DATASET_ID = {"esc50": 1, "us8k": 2}
TEST_SPACE = 24680
AUG_WHITE_SPACE = 13579
AUG_REAL_SPACE = 97531


def env_id(env: str) -> int:
    return int.from_bytes(env.encode()[:8].ljust(8, b"\0"), "little") % 1_000_003


def demand_segment(rec: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """A random n-sample excerpt of a DEMAND recording (tiled if the recording were shorter)."""
    if len(rec) <= n:
        reps = int(np.ceil(n / len(rec))) + 1
        rec = np.tile(np.asarray(rec), reps)
    start = int(rng.integers(0, len(rec) - n))
    seg = np.asarray(rec[start:start + n], dtype=np.float32)
    seg = seg - seg.mean()
    return seg / (seg.std() + 1e-12)


def condition_name(source: str, snr_db: float) -> str:
    return f"{source}_{int(snr_db)}dB"


def test_conditions(cfg) -> list[tuple[str, str, float]]:
    """(condition name, noise source, SNR) for every noisy test condition."""
    srcs = (["white"] if cfg["noise"].get("white_test", True) else []) + list(cfg["demand"]["test_envs"])
    return [(condition_name(s, snr), s, snr) for s in srcs for snr in cfg["noise"]["test_snrs_db"]]


def test_mix(dataset: str, clip_idx: int, source: str, snr_db: float, clean: np.ndarray, demand) -> np.ndarray:
    if dataset == "esc50" and source == "white":  # identical to the research project's white-noise test set
        return nz.test_condition(clip_idx, "white", snr_db, clean)
    rng = np.random.default_rng([TEST_SPACE, DATASET_ID[dataset], clip_idx, env_id(source),
                                 int(round(snr_db * 10)) + 1000])
    if source == "white":
        noise = nz.colored_noise("white", len(clean), rng)
    else:
        noise = demand_segment(demand[source], len(clean), rng)
    return nz.mix_at_snr(clean, noise, snr_db)


def aug_white(dataset: str, clip_idx: int, clean: np.ndarray, snr_range) -> tuple[np.ndarray, float]:
    if dataset == "esc50":  # identical to the research project's noisy support copies
        return nz.augmentation(clip_idx, "white", tuple(snr_range), clean)
    rng = np.random.default_rng([AUG_WHITE_SPACE, DATASET_ID[dataset], clip_idx])
    snr = float(rng.uniform(*snr_range))
    return nz.mix_at_snr(clean, nz.colored_noise("white", len(clean), rng), snr), snr


def aug_real(dataset: str, clip_idx: int, clean: np.ndarray, snr_range, demand, envs) -> tuple[np.ndarray, float, str]:
    rng = np.random.default_rng([AUG_REAL_SPACE, DATASET_ID[dataset], clip_idx])
    env = envs[int(rng.integers(0, len(envs)))]
    snr = float(rng.uniform(*snr_range))
    return nz.mix_at_snr(clean, demand_segment(demand[env], len(clean), rng), snr), snr, env


def repeat_pad(x: np.ndarray, n_total: int) -> np.ndarray:
    """Exactly what laion_clap does for clips shorter than 10 s ('repeatpad'): repeat, then zero-pad."""
    if len(x) >= n_total:
        return x[:n_total]
    reps = n_total // len(x)
    y = np.tile(x, reps)
    return np.pad(y, (0, n_total - len(y))).astype(np.float32)


# ---------------------------------------------------------------- missing audio content

MISSING_SPACE = 55511
MISSING_KINDS = ("drop50", "trunc1s")


def missing_conditions(cfg) -> list[str]:
    return [m for m in cfg["noise"].get("missing_test", []) if m in MISSING_KINDS]


def missing_mix(dataset: str, clip_idx: int, kind: str, clean: np.ndarray, sr: int) -> np.ndarray:
    """Incomplete recordings (no added noise).

    drop50   packet loss: every 100 ms frame is zeroed with probability 0.5 (fixed per clip)
    trunc1s  the recording stops after 1 s; like laion_clap, the 1 s is repeated to the original length
    """
    x = np.asarray(clean, dtype=np.float32)
    if kind == "drop50":
        rng = np.random.default_rng([MISSING_SPACE, DATASET_ID[dataset], clip_idx])
        hop = sr // 10
        n_frames = int(np.ceil(len(x) / hop))
        keep = rng.random(n_frames) >= 0.5
        if not keep.any():
            keep[rng.integers(0, n_frames)] = True
        return (x * np.repeat(keep, hop)[: len(x)]).astype(np.float32)
    if kind == "trunc1s":
        return repeat_pad(x[:sr], len(x))
    raise ValueError(kind)
