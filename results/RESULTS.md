# Results

Accuracy in %, mean ± sd over (test fold, seed) runs. Columns: `clean`; `white` = synthetic white noise; `real` = average over the DEMAND test environments (DKITCHEN, PCAFETER, STRAFFIC, TMETRO) at [20, 10, 5, 0] dB, never used to build support copies or to choose any setting; `real_0dB` = the same at 0 dB; `drop50` / `trunc1s` = incomplete recordings (half of the 100 ms frames lost / only the first second).

## esc50

### 1. Main results: reference, unimodal and fused systems

**K = 1**

| method | clean | white | real | real_0dB | drop50 | trunc1s |
|---|---|---|---|---|---|---|
| Zero-shot (text only) | 92.3 ± 1.1 | 81.0 ± 1.0 | 83.5 ± 0.9 | 75.2 ± 1.1 | 77.8 ± 1.4 | 74.2 ± 1.5 |
| Tip-Adapter, clean (reference) | 94.2 ± 1.0 | 83.1 ± 0.8 | 85.8 ± 0.8 | 77.4 ± 1.2 | 81.3 ± 1.6 | 77.4 ± 1.5 |
| Audio cache, +real | 86.7 ± 2.5 | 72.5 ± 3.1 | 76.4 ± 1.8 | 66.7 ± 2.3 | 73.7 ± 3.6 | 70.2 ± 2.9 |
| Audio probe, +real | 88.2 ± 2.4 | 75.0 ± 2.7 | 78.8 ± 1.9 | 69.7 ± 2.4 | 72.5 ± 3.5 | 70.6 ± 2.8 |
| Tip-Adapter, +real | 94.5 ± 0.9 | 83.2 ± 0.8 | 86.6 ± 0.9 | 78.4 ± 1.2 | 82.0 ± 1.7 | 78.2 ± 2.3 |
| Fixed fusion, +real | 93.9 ± 1.9 | 83.0 ± 1.7 | 86.1 ± 1.8 | 78.2 ± 2.2 | 80.9 ± 2.5 | 77.4 ± 2.8 |
| Noise-aware fusion, +real (proposed) | 94.0 ± 1.5 | 83.3 ± 1.7 | 86.4 ± 1.6 | 78.5 ± 2.0 | 80.9 ± 2.7 | 77.5 ± 2.4 |

**K = 4**

| method | clean | white | real | real_0dB | drop50 | trunc1s |
|---|---|---|---|---|---|---|
| Zero-shot (text only) | 92.3 ± 1.1 | 81.0 ± 1.0 | 83.5 ± 0.9 | 75.2 ± 1.1 | 77.8 ± 1.4 | 74.2 ± 1.5 |
| Tip-Adapter, clean (reference) | 95.3 ± 0.7 | 85.1 ± 1.1 | 87.7 ± 1.0 | 79.7 ± 1.5 | 83.7 ± 1.5 | 80.2 ± 2.1 |
| Audio cache, +real | 94.6 ± 0.8 | 83.6 ± 1.2 | 87.2 ± 1.1 | 79.0 ± 1.6 | 83.4 ± 2.1 | 79.7 ± 1.9 |
| Audio probe, +real | 95.4 ± 1.1 | 84.2 ± 1.2 | 88.6 ± 0.9 | 81.0 ± 1.5 | 82.0 ± 2.1 | 79.0 ± 2.4 |
| Tip-Adapter, +real | 95.4 ± 0.7 | 85.2 ± 1.0 | 88.7 ± 0.9 | 81.1 ± 1.3 | 84.6 ± 1.8 | 80.3 ± 1.9 |
| Fixed fusion, +real | 95.9 ± 0.9 | 85.6 ± 1.0 | 89.1 ± 1.0 | 81.7 ± 1.4 | 83.8 ± 2.1 | 79.8 ± 2.5 |
| Noise-aware fusion, +real (proposed) | 96.0 ± 0.5 | 85.6 ± 0.9 | 89.5 ± 0.9 | 82.1 ± 1.3 | 83.7 ± 2.0 | 79.7 ± 2.2 |

**K = 16**

| method | clean | white | real | real_0dB | drop50 | trunc1s |
|---|---|---|---|---|---|---|
| Zero-shot (text only) | 92.3 ± 1.1 | 81.0 ± 1.0 | 83.5 ± 0.9 | 75.2 ± 1.1 | 77.8 ± 1.4 | 74.2 ± 1.5 |
| Tip-Adapter, clean (reference) | 96.1 ± 0.7 | 85.8 ± 1.0 | 88.5 ± 0.9 | 80.5 ± 1.3 | 85.1 ± 1.8 | 82.1 ± 1.9 |
| Audio cache, +real | 96.3 ± 0.5 | 86.0 ± 1.0 | 89.5 ± 0.9 | 82.0 ± 1.2 | 85.6 ± 1.7 | 82.6 ± 2.2 |
| Audio probe, +real | 96.7 ± 0.7 | 86.4 ± 1.0 | 90.4 ± 0.7 | 83.4 ± 1.2 | 84.1 ± 1.7 | 81.1 ± 2.5 |
| Tip-Adapter, +real | 96.4 ± 0.5 | 86.1 ± 1.1 | 89.8 ± 0.9 | 82.6 ± 1.2 | 85.5 ± 1.7 | 81.9 ± 1.6 |
| Fixed fusion, +real | 96.7 ± 0.6 | 86.5 ± 0.9 | 90.5 ± 0.7 | 83.3 ± 1.2 | 84.3 ± 1.7 | 81.0 ± 2.5 |
| Noise-aware fusion, +real (proposed) | 96.8 ± 0.7 | 86.7 ± 1.1 | 90.5 ± 0.8 | 83.4 ± 1.4 | 84.6 ± 1.8 | 81.1 ± 2.5 |

All 15 methods: `tables/all_methods_esc50.csv`.

![](figures/snr_esc50.png)

![](figures/k_esc50.png)

### 2. Ablations (paired differences, points, 95% t-interval, runs better / all)

**K = 1**

| comparison | measures | clean | real | real_0dB |
|---|---|---|---|---|
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, clean (reference) | proposed system vs reference system | -0.17 [-1.00, +0.66] 6/15 | +0.57 [-0.27, +1.41] 12/15 | +1.04 [+0.14, +1.94] 12/15 |
| Noise-aware fusion, +real (proposed) vs Zero-shot (text only) | adding K audio examples to the text classifier | +1.72 [+1.01, +2.42] 15/15 | +2.86 [+2.22, +3.49] 15/15 | +3.24 [+2.41, +4.07] 15/15 |
| Fixed fusion, +real vs Audio probe, +real | adding the text modality to the audio probe | +5.67 [+3.92, +7.41] 15/15 | +7.31 [+6.01, +8.60] 15/15 | +8.50 [+7.09, +9.91] 15/15 |
| Fixed fusion, +real vs Audio cache, +real | adding the text modality, vs audio-only cache | +7.20 [+5.25, +9.15] 15/15 | +9.68 [+8.10, +11.27] 15/15 | +11.41 [+9.65, +13.17] 15/15 |
| Noise-aware fusion, +real (proposed) vs Fixed fusion, +real | noise-aware weight vs fixed weight (proposed component) | +0.10 [-0.27, +0.47] 5/15 | +0.27 [-0.01, +0.56] 10/15 | +0.32 [-0.08, +0.73] 10/15 |
| Fixed fusion, +real vs Fixed fusion, clean | noisy support copies (real) vs none | +0.63 [-0.75, +2.02] 10/15 | +1.73 [+0.47, +2.98] 13/15 | +2.06 [+0.78, +3.34] 13/15 |
| Noise-aware fusion, +real (proposed) vs Noise-aware fusion, +white | real-noise copies vs white-noise copies | -0.27 [-0.91, +0.38] 4/15 | +0.22 [-0.32, +0.76] 10/15 | +0.33 [-0.33, +0.98] 9/15 |
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, +real | probe fusion vs Tip-Adapter cache on the same data | -0.48 [-1.20, +0.23] 6/15 | -0.15 [-0.94, +0.64] 10/15 | +0.05 [-0.86, +0.97] 10/15 |

**K = 4**

| comparison | measures | clean | real | real_0dB |
|---|---|---|---|---|
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, clean (reference) | proposed system vs reference system | +0.67 [+0.25, +1.08] 13/15 | +1.74 [+1.35, +2.13] 15/15 | +2.42 [+1.95, +2.89] 15/15 |
| Noise-aware fusion, +real (proposed) vs Zero-shot (text only) | adding K audio examples to the text classifier | +3.68 [+3.04, +4.33] 15/15 | +5.91 [+5.58, +6.23] 15/15 | +6.84 [+6.47, +7.21] 15/15 |
| Fixed fusion, +real vs Audio probe, +real | adding the text modality to the audio probe | +0.50 [-0.10, +1.10] 6/15 | +0.44 [+0.12, +0.77] 9/15 | +0.69 [+0.32, +1.06] 10/15 |
| Fixed fusion, +real vs Audio cache, +real | adding the text modality, vs audio-only cache | +1.33 [+0.81, +1.86] 14/15 | +1.86 [+1.47, +2.24] 15/15 | +2.63 [+2.05, +3.21] 15/15 |
| Noise-aware fusion, +real (proposed) vs Fixed fusion, +real | noise-aware weight vs fixed weight (proposed component) | +0.05 [-0.33, +0.43] 4/15 | +0.39 [+0.08, +0.71] 9/15 | +0.43 [+0.07, +0.78] 9/15 |
| Fixed fusion, +real vs Fixed fusion, clean | noisy support copies (real) vs none | +0.28 [-0.48, +1.04] 8/15 | +1.76 [+0.96, +2.56] 13/15 | +3.07 [+1.84, +4.31] 15/15 |
| Noise-aware fusion, +real (proposed) vs Noise-aware fusion, +white | real-noise copies vs white-noise copies | +0.00 [-0.25, +0.25] 5/15 | +1.39 [+0.87, +1.91] 15/15 | +2.48 [+1.65, +3.32] 15/15 |
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, +real | probe fusion vs Tip-Adapter cache on the same data | +0.55 [+0.02, +1.08] 9/15 | +0.79 [+0.43, +1.15] 13/15 | +0.99 [+0.42, +1.55] 13/15 |

**K = 16**

| comparison | measures | clean | real | real_0dB |
|---|---|---|---|---|
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, clean (reference) | proposed system vs reference system | +0.67 [+0.19, +1.14] 12/15 | +1.99 [+1.54, +2.43] 15/15 | +2.91 [+2.32, +3.50] 15/15 |
| Noise-aware fusion, +real (proposed) vs Zero-shot (text only) | adding K audio examples to the text classifier | +4.45 [+3.60, +5.30] 15/15 | +6.91 [+6.56, +7.25] 15/15 | +8.14 [+7.63, +8.64] 15/15 |
| Fixed fusion, +real vs Audio probe, +real | adding the text modality to the audio probe | +0.05 [-0.20, +0.30] 1/15 | +0.03 [-0.05, +0.12] 1/15 | -0.01 [-0.04, +0.02] 1/15 |
| Fixed fusion, +real vs Audio cache, +real | adding the text modality, vs audio-only cache | +0.43 [+0.13, +0.74] 11/15 | +0.92 [+0.54, +1.29] 14/15 | +1.30 [+0.94, +1.67] 14/15 |
| Noise-aware fusion, +real (proposed) vs Fixed fusion, +real | noise-aware weight vs fixed weight (proposed component) | +0.02 [-0.13, +0.16] 3/15 | -0.02 [-0.18, +0.15] 2/15 | +0.02 [-0.21, +0.26] 2/15 |
| Fixed fusion, +real vs Fixed fusion, clean | noisy support copies (real) vs none | -0.52 [-0.97, -0.07] 3/15 | +2.00 [+1.65, +2.35] 15/15 | +3.82 [+3.28, +4.36] 15/15 |
| Noise-aware fusion, +real (proposed) vs Noise-aware fusion, +white | real-noise copies vs white-noise copies | -0.30 [-0.76, +0.16] 4/15 | +1.54 [+1.21, +1.88] 15/15 | +3.09 [+2.48, +3.70] 15/15 |
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, +real | probe fusion vs Tip-Adapter cache on the same data | +0.33 [-0.05, +0.71] 11/15 | +0.70 [+0.33, +1.06] 13/15 | +0.73 [+0.27, +1.20] 11/15 |

### 3. Unreliable inputs

Corrupted audio: columns `real`, `white` above. Missing audio content: columns `drop50`, `trunc1s` above. Unreliable support or prompts (re-run with the perturbation, same folds and seeds):

Accuracy under real noise (`real` column):

| K | method | no stress | 30% wrong support labels (conflicting) | 30% of classes without examples (missing) | 30% of prompts name another class (conflicting) |
|---|---|---|---|---|---|
| 4 | Zero-shot (text only) | 83.5 ± 0.9 | 83.5 ± 0.9 | 83.5 ± 0.9 | 59.0 ± 1.7 |
| 4 | Tip-Adapter, clean (reference) | 87.7 ± 1.0 | 86.0 ± 1.4 | 84.6 ± 0.8 | 84.7 ± 1.4 |
| 4 | Audio probe, +real | 88.6 ± 0.9 | 66.1 ± 2.7 | 62.9 ± 1.3 | 88.6 ± 0.9 |
| 4 | Tip-Adapter, +real | 88.7 ± 0.9 | 86.9 ± 1.1 | 85.2 ± 0.8 | 87.4 ± 1.2 |
| 4 | Fixed fusion, +real | 89.1 ± 1.0 | 86.9 ± 1.0 | 85.0 ± 1.6 | 88.6 ± 0.9 |
| 4 | Noise-aware fusion, +real (proposed) | 89.5 ± 0.9 | 86.8 ± 1.0 | 85.1 ± 1.6 | 88.6 ± 0.9 |
| 16 | Zero-shot (text only) | 83.5 ± 0.9 | 83.5 ± 0.9 | 83.5 ± 0.9 | 59.0 ± 1.3 |
| 16 | Tip-Adapter, clean (reference) | 88.5 ± 0.9 | 87.7 ± 1.2 | 85.3 ± 1.2 | 87.6 ± 0.7 |
| 16 | Audio probe, +real | 90.4 ± 0.7 | 87.4 ± 1.1 | 64.8 ± 0.9 | 90.4 ± 0.7 |
| 16 | Tip-Adapter, +real | 89.8 ± 0.9 | 88.9 ± 1.1 | 86.0 ± 1.4 | 89.2 ± 0.7 |
| 16 | Fixed fusion, +real | 90.5 ± 0.7 | 88.8 ± 1.0 | 87.1 ± 1.8 | 90.4 ± 0.7 |
| 16 | Noise-aware fusion, +real (proposed) | 90.5 ± 0.8 | 89.1 ± 1.0 | 86.9 ± 1.7 | 90.4 ± 0.7 |

![](figures/stress_esc50_k4.png)

![](figures/stress_esc50_k16.png)

### 4. Quality and resources

Adapter cost on top of the CLAP encoder (embeddings given; tuning includes the validation search):

| k | method | acc_real | tune_s | score_us_per_clip | stored_values |
|---|---|---|---|---|---|
| 1 | Zero-shot (text only) | 83.54 | 0.00 | 1.19 | 25600 |
| 1 | Tip-Adapter, clean (reference) | 85.83 | 0.00 | 2.47 | 51200 |
| 1 | Audio cache, +real | 76.44 | 0.01 | 3.76 | 51200 |
| 1 | Audio probe, +real | 78.82 | 0.37 | 3.76 | 25650 |
| 1 | Tip-Adapter, +real | 86.55 | 0.01 | 3.76 | 76800 |
| 1 | Fixed fusion, +real | 86.13 | 0.37 | 3.76 | 51250 |
| 1 | Noise-aware fusion, +real (proposed) | 86.40 | 0.43 | 3.76 | 51763 |
| 4 | Zero-shot (text only) | 83.54 | 0.00 | 0.95 | 25600 |
| 4 | Tip-Adapter, clean (reference) | 87.71 | 0.01 | 2.70 | 128000 |
| 4 | Audio cache, +real | 87.20 | 0.02 | 3.29 | 204800 |
| 4 | Audio probe, +real | 88.62 | 0.52 | 3.29 | 25650 |
| 4 | Tip-Adapter, +real | 88.66 | 0.02 | 3.29 | 230400 |
| 4 | Fixed fusion, +real | 89.06 | 0.52 | 3.29 | 51250 |
| 4 | Noise-aware fusion, +real (proposed) | 89.45 | 0.57 | 3.29 | 51763 |
| 16 | Zero-shot (text only) | 83.54 | 0.00 | 0.78 | 25600 |
| 16 | Tip-Adapter, clean (reference) | 88.46 | 0.02 | 6.10 | 435200 |
| 16 | Audio cache, +real | 89.55 | 0.07 | 7.60 | 819200 |
| 16 | Audio probe, +real | 90.43 | 0.81 | 7.60 | 25650 |
| 16 | Tip-Adapter, +real | 89.75 | 0.05 | 7.60 | 844800 |
| 16 | Fixed fusion, +real | 90.47 | 0.81 | 7.60 | 51250 |
| 16 | Noise-aware fusion, +real (proposed) | 90.45 | 0.86 | 7.60 | 51763 |

### 5. Failure analysis

**Hardest classes at 0 dB real noise (proposed, K = 4, seed 0):**

| class | clean | real_0dB | drop |
|---|---|---|---|
| wind | 57.50 | 36.25 | 21.25 |
| airplane | 92.50 | 37.50 | 55.00 |
| thunderstorm | 97.50 | 49.38 | 48.12 |
| engine | 92.50 | 56.25 | 36.25 |
| helicopter | 72.50 | 58.75 | 13.75 |
| washing machine | 67.50 | 61.25 | 6.25 |
| breathing | 100.00 | 67.50 | 32.50 |
| mouse click | 100.00 | 68.12 | 31.88 |

**Most frequent confusions at 0 dB real noise:**

| true | predicted | count |
|---|---|---|
| wind | train | 32 |
| vacuum cleaner | washing machine | 29 |
| airplane | helicopter | 23 |
| thunderstorm | train | 23 |
| helicopter | washing machine | 22 |
| thunderstorm | wind | 22 |
| washing machine | helicopter | 20 |
| airplane | wind | 20 |

Share of all 0 dB errors that go to the 3 most predicted wrong classes (train, washing machine, helicopter): 31% (error rate 18.1%).

**Which modality is right (% of test clips; text = zero-shot, audio = probe +real):**

| condition | both_right | only_text | only_audio | both_wrong | fused_right | oracle | fused_right_when_one_right |
|---|---|---|---|---|---|---|---|
| clean | 90.05 | 2.25 | 4.90 | 2.80 | 95.70 | 97.20 | 77.62 |
| real 0 dB | 70.21 | 5.03 | 10.69 | 14.07 | 81.91 | 85.92 | 72.87 |
| drop50 | 72.20 | 5.60 | 9.45 | 12.75 | 82.85 | 87.25 | 68.11 |
| trunc1s | 69.35 | 4.90 | 8.95 | 16.80 | 79.20 | 83.20 | 68.95 |

`oracle` = accuracy if the better modality were known for every clip; `fused_right_when_one_right` = how often the proposed fusion picks the right one when the two disagree.

Noise estimator and resulting text weight per test condition: `tables/failure_estimator_esc50.csv`.

![](figures/estimator_esc50.png)

## us8k

### 1. Main results: reference, unimodal and fused systems

**K = 1**

| method | clean | white | real | real_0dB | drop50 | trunc1s |
|---|---|---|---|---|---|---|
| Zero-shot (text only) | 77.5 ± 4.1 | 71.0 ± 4.6 | 71.0 ± 3.5 | 64.5 ± 3.7 | 65.3 ± 4.5 | 65.8 ± 4.4 |
| Tip-Adapter, clean (reference) | 78.9 ± 4.8 | 72.5 ± 4.7 | 72.5 ± 4.0 | 65.9 ± 3.9 | 67.8 ± 5.5 | 68.3 ± 5.3 |
| Audio cache, +real | 62.6 ± 8.7 | 55.1 ± 6.8 | 56.5 ± 8.3 | 50.3 ± 8.2 | 52.1 ± 9.3 | 54.0 ± 8.3 |
| Audio probe, +real | 64.3 ± 8.2 | 56.2 ± 6.7 | 59.3 ± 7.8 | 53.5 ± 7.7 | 54.8 ± 8.9 | 56.4 ± 8.0 |
| Tip-Adapter, +real | 78.7 ± 4.8 | 72.4 ± 4.6 | 72.6 ± 4.1 | 66.4 ± 4.1 | 68.0 ± 5.4 | 68.1 ± 5.2 |
| Fixed fusion, +real | 78.3 ± 4.3 | 71.9 ± 4.9 | 72.1 ± 4.0 | 65.7 ± 4.1 | 66.7 ± 5.0 | 67.1 ± 4.6 |
| Noise-aware fusion, +real (proposed) | 78.0 ± 4.5 | 72.0 ± 4.9 | 72.3 ± 4.0 | 65.9 ± 4.2 | 66.5 ± 5.0 | 67.4 ± 4.8 |

**K = 4**

| method | clean | white | real | real_0dB | drop50 | trunc1s |
|---|---|---|---|---|---|---|
| Zero-shot (text only) | 77.5 ± 4.1 | 71.0 ± 4.6 | 71.0 ± 3.5 | 64.5 ± 3.7 | 65.3 ± 4.5 | 65.8 ± 4.4 |
| Tip-Adapter, clean (reference) | 79.5 ± 4.2 | 73.8 ± 4.5 | 73.1 ± 3.6 | 66.4 ± 4.1 | 68.9 ± 4.5 | 69.4 ± 4.8 |
| Audio cache, +real | 75.5 ± 4.7 | 67.2 ± 5.1 | 69.3 ± 4.2 | 62.6 ± 4.9 | 63.6 ± 6.1 | 66.5 ± 4.9 |
| Audio probe, +real | 78.8 ± 3.9 | 67.7 ± 5.0 | 72.5 ± 3.7 | 65.8 ± 4.2 | 66.9 ± 5.4 | 69.6 ± 4.9 |
| Tip-Adapter, +real | 79.7 ± 3.8 | 73.7 ± 4.5 | 73.8 ± 3.5 | 67.9 ± 4.0 | 69.1 ± 4.9 | 69.2 ± 4.6 |
| Fixed fusion, +real | 79.9 ± 3.9 | 71.4 ± 5.7 | 73.8 ± 3.4 | 67.4 ± 3.6 | 68.3 ± 4.1 | 69.8 ± 4.3 |
| Noise-aware fusion, +real (proposed) | 80.3 ± 4.0 | 72.4 ± 5.7 | 74.6 ± 3.7 | 68.4 ± 3.9 | 68.8 ± 4.5 | 70.5 ± 4.3 |

**K = 16**

| method | clean | white | real | real_0dB | drop50 | trunc1s |
|---|---|---|---|---|---|---|
| Zero-shot (text only) | 77.5 ± 4.1 | 71.0 ± 4.6 | 71.0 ± 3.5 | 64.5 ± 3.7 | 65.3 ± 4.5 | 65.8 ± 4.4 |
| Tip-Adapter, clean (reference) | 82.5 ± 3.7 | 75.5 ± 3.5 | 75.9 ± 3.2 | 69.2 ± 3.6 | 72.8 ± 4.8 | 73.7 ± 4.4 |
| Audio cache, +real | 82.4 ± 2.9 | 73.9 ± 3.4 | 76.6 ± 2.7 | 70.6 ± 3.1 | 73.0 ± 4.2 | 73.8 ± 3.6 |
| Audio probe, +real | 84.3 ± 3.3 | 72.6 ± 4.3 | 78.8 ± 2.6 | 73.1 ± 3.0 | 73.0 ± 5.7 | 74.8 ± 3.7 |
| Tip-Adapter, +real | 82.4 ± 3.4 | 75.8 ± 3.7 | 76.8 ± 3.3 | 70.9 ± 3.7 | 73.1 ± 4.5 | 73.7 ± 4.2 |
| Fixed fusion, +real | 84.2 ± 3.3 | 73.1 ± 4.5 | 78.5 ± 2.9 | 72.8 ± 3.4 | 73.1 ± 5.7 | 74.8 ± 3.8 |
| Noise-aware fusion, +real (proposed) | 84.5 ± 3.3 | 73.6 ± 4.3 | 79.0 ± 2.6 | 73.3 ± 3.0 | 73.6 ± 5.4 | 75.0 ± 3.8 |

All 15 methods: `tables/all_methods_us8k.csv`.

![](figures/snr_us8k.png)

![](figures/k_us8k.png)

### 2. Ablations (paired differences, points, 95% t-interval, runs better / all)

**K = 1**

| comparison | measures | clean | real | real_0dB |
|---|---|---|---|---|
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, clean (reference) | proposed system vs reference system | -0.84 [-1.63, -0.05] 10/30 | -0.19 [-0.75, +0.37] 13/30 | +0.05 [-0.53, +0.63] 13/30 |
| Noise-aware fusion, +real (proposed) vs Zero-shot (text only) | adding K audio examples to the text classifier | +0.59 [-0.23, +1.41] 14/30 | +1.28 [+0.62, +1.94] 20/30 | +1.43 [+0.73, +2.13] 19/30 |
| Fixed fusion, +real vs Audio probe, +real | adding the text modality to the audio probe | +13.93 [+11.45, +16.41] 29/30 | +12.76 [+10.32, +15.19] 29/30 | +12.15 [+9.78, +14.53] 29/30 |
| Fixed fusion, +real vs Audio cache, +real | adding the text modality, vs audio-only cache | +15.70 [+13.17, +18.24] 30/30 | +15.56 [+13.02, +18.09] 29/30 | +15.38 [+12.94, +17.82] 30/30 |
| Noise-aware fusion, +real (proposed) vs Fixed fusion, +real | noise-aware weight vs fixed weight (proposed component) | -0.23 [-0.72, +0.26] 9/30 | +0.22 [-0.02, +0.45] 14/30 | +0.25 [+0.02, +0.49] 15/30 |
| Fixed fusion, +real vs Fixed fusion, clean | noisy support copies (real) vs none | -0.14 [-0.70, +0.42] 12/30 | +0.00 [-0.54, +0.54] 14/30 | +0.19 [-0.38, +0.77] 13/30 |
| Noise-aware fusion, +real (proposed) vs Noise-aware fusion, +white | real-noise copies vs white-noise copies | +0.77 [+0.06, +1.47] 16/30 | +1.30 [+0.47, +2.13] 21/30 | +1.31 [+0.38, +2.23] 19/30 |
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, +real | probe fusion vs Tip-Adapter cache on the same data | -0.63 [-1.54, +0.28] 14/30 | -0.34 [-0.95, +0.27] 14/30 | -0.43 [-1.03, +0.16] 11/30 |

**K = 4**

| comparison | measures | clean | real | real_0dB |
|---|---|---|---|---|
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, clean (reference) | proposed system vs reference system | +0.80 [-0.18, +1.78] 16/30 | +1.53 [+0.61, +2.46] 24/30 | +2.06 [+1.01, +3.10] 25/30 |
| Noise-aware fusion, +real (proposed) vs Zero-shot (text only) | adding K audio examples to the text classifier | +2.81 [+1.40, +4.21] 25/30 | +3.63 [+2.33, +4.93] 27/30 | +3.94 [+2.81, +5.06] 28/30 |
| Fixed fusion, +real vs Audio probe, +real | adding the text modality to the audio probe | +1.12 [+0.07, +2.17] 12/30 | +1.28 [+0.10, +2.45] 13/30 | +1.60 [+0.32, +2.89] 13/30 |
| Fixed fusion, +real vs Audio cache, +real | adding the text modality, vs audio-only cache | +4.45 [+2.94, +5.96] 24/30 | +4.45 [+2.97, +5.92] 27/30 | +4.84 [+3.22, +6.46] 26/30 |
| Noise-aware fusion, +real (proposed) vs Fixed fusion, +real | noise-aware weight vs fixed weight (proposed component) | +0.35 [-0.23, +0.93] 12/30 | +0.85 [+0.28, +1.43] 16/30 | +0.99 [+0.39, +1.60] 15/30 |
| Fixed fusion, +real vs Fixed fusion, clean | noisy support copies (real) vs none | -0.33 [-1.36, +0.71] 14/30 | +0.96 [-0.11, +2.03] 23/30 | +2.14 [+0.84, +3.45] 23/30 |
| Noise-aware fusion, +real (proposed) vs Noise-aware fusion, +white | real-noise copies vs white-noise copies | +0.69 [-0.22, +1.60] 20/30 | +1.35 [+0.56, +2.14] 25/30 | +1.56 [+0.79, +2.32] 26/30 |
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, +real | probe fusion vs Tip-Adapter cache on the same data | +0.60 [-0.38, +1.59] 19/30 | +0.79 [-0.14, +1.71] 19/30 | +0.55 [-0.42, +1.51] 19/30 |

**K = 16**

| comparison | measures | clean | real | real_0dB |
|---|---|---|---|---|
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, clean (reference) | proposed system vs reference system | +1.91 [+0.90, +2.93] 25/30 | +3.11 [+2.54, +3.68] 29/30 | +4.11 [+3.54, +4.68] 29/30 |
| Noise-aware fusion, +real (proposed) vs Zero-shot (text only) | adding K audio examples to the text classifier | +7.01 [+5.81, +8.20] 29/30 | +7.99 [+7.13, +8.85] 30/30 | +8.78 [+7.89, +9.66] 30/30 |
| Fixed fusion, +real vs Audio probe, +real | adding the text modality to the audio probe | -0.13 [-0.67, +0.40] 3/30 | -0.28 [-0.74, +0.17] 2/30 | -0.32 [-0.75, +0.11] 1/30 |
| Fixed fusion, +real vs Audio cache, +real | adding the text modality, vs audio-only cache | +1.77 [+0.78, +2.77] 24/30 | +1.92 [+1.35, +2.50] 27/30 | +2.19 [+1.65, +2.73] 28/30 |
| Noise-aware fusion, +real (proposed) vs Fixed fusion, +real | noise-aware weight vs fixed weight (proposed component) | +0.29 [-0.00, +0.58] 7/30 | +0.46 [+0.15, +0.76] 9/30 | +0.50 [+0.13, +0.86] 8/30 |
| Fixed fusion, +real vs Fixed fusion, clean | noisy support copies (real) vs none | -0.36 [-0.95, +0.23] 12/30 | +1.46 [+1.01, +1.91] 27/30 | +2.95 [+2.36, +3.55] 30/30 |
| Noise-aware fusion, +real (proposed) vs Noise-aware fusion, +white | real-noise copies vs white-noise copies | +0.86 [+0.24, +1.49] 21/30 | +1.40 [+0.87, +1.94] 26/30 | +1.99 [+1.38, +2.60] 28/30 |
| Noise-aware fusion, +real (proposed) vs Tip-Adapter, +real | probe fusion vs Tip-Adapter cache on the same data | +2.03 [+1.16, +2.89] 25/30 | +2.20 [+1.64, +2.76] 28/30 | +2.34 [+1.73, +2.95] 29/30 |

### 3. Unreliable inputs

Corrupted audio: columns `real`, `white` above. Missing audio content: columns `drop50`, `trunc1s` above. Unreliable support or prompts (re-run with the perturbation, same folds and seeds):

Accuracy under real noise (`real` column):

| K | method | no stress | 30% wrong support labels (conflicting) | 30% of classes without examples (missing) | 30% of prompts name another class (conflicting) |
|---|---|---|---|---|---|
| 4 | Zero-shot (text only) | 71.0 ± 3.5 | 71.0 ± 3.5 | 71.0 ± 3.5 | 50.1 ± 5.5 |
| 4 | Tip-Adapter, clean (reference) | 73.1 ± 3.6 | 72.1 ± 3.0 | 72.1 ± 3.3 | 68.5 ± 3.8 |
| 4 | Audio probe, +real | 72.5 ± 3.7 | 49.7 ± 8.5 | 54.2 ± 5.5 | 72.5 ± 3.7 |
| 4 | Tip-Adapter, +real | 73.8 ± 3.5 | 72.5 ± 2.9 | 72.3 ± 3.3 | 70.2 ± 3.4 |
| 4 | Fixed fusion, +real | 73.8 ± 3.4 | 73.0 ± 2.8 | 71.8 ± 3.9 | 72.5 ± 3.7 |
| 4 | Noise-aware fusion, +real (proposed) | 74.6 ± 3.7 | 73.1 ± 2.8 | 71.9 ± 3.8 | 72.6 ± 3.7 |
| 16 | Zero-shot (text only) | 71.0 ± 3.5 | 71.0 ± 3.5 | 71.0 ± 3.5 | 52.1 ± 5.6 |
| 16 | Tip-Adapter, clean (reference) | 75.9 ± 3.2 | 73.9 ± 3.5 | 72.1 ± 3.3 | 74.6 ± 3.0 |
| 16 | Audio probe, +real | 78.8 ± 2.6 | 72.1 ± 3.9 | 58.3 ± 5.0 | 78.8 ± 2.6 |
| 16 | Tip-Adapter, +real | 76.8 ± 3.3 | 74.3 ± 3.4 | 72.0 ± 3.3 | 76.2 ± 3.0 |
| 16 | Fixed fusion, +real | 78.5 ± 2.9 | 75.4 ± 3.5 | 73.9 ± 3.4 | 78.8 ± 2.6 |
| 16 | Noise-aware fusion, +real (proposed) | 79.0 ± 2.6 | 75.8 ± 3.7 | 73.9 ± 3.6 | 78.8 ± 2.6 |

![](figures/stress_us8k_k4.png)

![](figures/stress_us8k_k16.png)

### 4. Quality and resources

Adapter cost on top of the CLAP encoder (embeddings given; tuning includes the validation search):

| k | method | acc_real | tune_s | score_us_per_clip | stored_values |
|---|---|---|---|---|---|
| 1 | Zero-shot (text only) | 70.99 | 0.00 | 1.11 | 5120 |
| 1 | Tip-Adapter, clean (reference) | 72.46 | 0.00 | 1.67 | 10240 |
| 1 | Audio cache, +real | 56.50 | 0.00 | 1.36 | 10240 |
| 1 | Audio probe, +real | 59.30 | 0.04 | 1.36 | 5130 |
| 1 | Tip-Adapter, +real | 72.61 | 0.01 | 1.36 | 15360 |
| 1 | Fixed fusion, +real | 72.05 | 0.04 | 1.36 | 10250 |
| 1 | Noise-aware fusion, +real (proposed) | 72.27 | 0.15 | 1.36 | 10763 |
| 4 | Zero-shot (text only) | 70.99 | 0.00 | 1.34 | 5120 |
| 4 | Tip-Adapter, clean (reference) | 73.09 | 0.01 | 2.20 | 25600 |
| 4 | Audio cache, +real | 69.32 | 0.01 | 1.71 | 40960 |
| 4 | Audio probe, +real | 72.49 | 0.08 | 1.71 | 5130 |
| 4 | Tip-Adapter, +real | 73.83 | 0.01 | 1.71 | 46080 |
| 4 | Fixed fusion, +real | 73.77 | 0.08 | 1.71 | 10250 |
| 4 | Noise-aware fusion, +real (proposed) | 74.62 | 0.18 | 1.71 | 10763 |
| 16 | Zero-shot (text only) | 70.99 | 0.00 | 1.10 | 5120 |
| 16 | Tip-Adapter, clean (reference) | 75.87 | 0.01 | 2.18 | 87040 |
| 16 | Audio cache, +real | 76.60 | 0.04 | 2.97 | 163840 |
| 16 | Audio probe, +real | 78.81 | 0.13 | 2.97 | 5130 |
| 16 | Tip-Adapter, +real | 76.78 | 0.03 | 2.97 | 168960 |
| 16 | Fixed fusion, +real | 78.52 | 0.13 | 2.97 | 10250 |
| 16 | Noise-aware fusion, +real (proposed) | 78.98 | 0.25 | 2.97 | 10763 |

### 5. Failure analysis

**Hardest classes at 0 dB real noise (proposed, K = 4, seed 0):**

| class | clean | real_0dB | drop |
|---|---|---|---|
| air conditioner | 51.20 | 43.85 | 7.35 |
| drilling | 69.50 | 45.52 | 23.98 |
| engine idling | 86.90 | 61.38 | 25.53 |
| car horn | 82.52 | 65.56 | 16.96 |
| jackhammer | 79.10 | 67.53 | 11.58 |
| gun shot | 99.73 | 82.49 | 17.25 |
| dog bark | 93.00 | 82.53 | 10.47 |
| street music | 88.80 | 82.62 | 6.17 |

**Most frequent confusions at 0 dB real noise:**

| true | predicted | count |
|---|---|---|
| air conditioner | engine idling | 955 |
| engine idling | air conditioner | 693 |
| jackhammer | engine idling | 637 |
| air conditioner | street music | 599 |
| drilling | jackhammer | 515 |
| drilling | engine idling | 442 |
| drilling | air conditioner | 395 |
| street music | children playing | 340 |

Share of all 0 dB errors that go to the 3 most predicted wrong classes (engine idling, street music, air conditioner): 61% (error rate 30.0%).

**Which modality is right (% of test clips; text = zero-shot, audio = probe +real):**

| condition | both_right | only_text | only_audio | both_wrong | fused_right | oracle | fused_right_when_one_right |
|---|---|---|---|---|---|---|---|
| clean | 69.96 | 7.52 | 9.93 | 12.59 | 82.40 | 87.41 | 68.24 |
| real 0 dB | 53.30 | 11.18 | 12.69 | 22.83 | 70.00 | 77.17 | 66.33 |
| drop50 | 54.03 | 11.35 | 14.32 | 20.30 | 70.96 | 79.70 | 63.01 |
| trunc1s | 57.05 | 8.82 | 13.34 | 20.79 | 72.15 | 79.21 | 65.74 |

`oracle` = accuracy if the better modality were known for every clip; `fused_right_when_one_right` = how often the proposed fusion picks the right one when the two disagree.

Noise estimator and resulting text weight per test condition: `tables/failure_estimator_us8k.csv`.

![](figures/estimator_us8k.png)

## CLAP audio encoder (shared by all methods)

```
{
  "device": "cuda:0",
  "n_clips": 50,
  "batch_size": 32,
  "parameters_M": 158.334169,
  "cuda": {
    "latency_bs1_ms_median": 29.721699997026008,
    "latency_bs1_ms_p90": 33.26478999661049,
    "peak_mem_bs1_MB": 653.38427734375,
    "per_clip_ms_batched": 8.264715999830514,
    "peak_mem_bs32_MB": 1659.72802734375,
    "gpu": "NVIDIA GeForce RTX 3080"
  },
  "cpu": {
    "latency_bs1_ms_median": 125.23890000011306,
    "latency_bs1_ms_p90": 169.8125300055835,
    "threads": 10
  }
}
```
