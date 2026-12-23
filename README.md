# Few-shot sound recognition under unreliable audio: noise-aware fusion of text and audio evidence

YZM5110 Practical Project, Emirhan Hasırcı.

Builds on the research project [clap-noise-robustness](https://github.com/EmirhanHasirci11/clap-noise-robustness)
(reproduction of LAION-CLAP zero-shot on ESC-50 and a noise-augmented few-shot cache under synthetic noise).

## 1. Problem, intended use and success criteria

**User.** Someone who wants a small sound-alert system for a specific place (a home, a workshop, a shop): it should
recognise a handful of sounds (door bell, alarm, glass breaking, dog bark, ...) and keep working when there is
background noise (kitchen, street, cafeteria, transport).

**What they have.** The names of the sounds they care about, and only a few recordings of each (1 to 16), made in
their own place. They have no time or data to train a model, and the deployment noise is not known in advance.

**Success criteria (measured, see Section 5).**
* Accuracy under *unseen real* background noise (DEMAND, 20 to 0 dB SNR) above the reference system
  (Tip-Adapter with clean examples), with no loss on clean audio.
* Robust behaviour when the evidence is unreliable: incomplete recordings, wrongly labelled examples, sounds without
  examples, and misleading sound names.
* Adapter cost negligible next to the CLAP encoder (milliseconds per clip, kilobytes of stored values).

## 2. Closest alternatives and novelty

| | Uses few labelled examples | Uses text (class names) | Evaluated under noise | Fusion adapts to how reliable each input is | Missing / conflicting inputs evaluated |
|---|---|---|---|---|---|
| CLAP zero-shot (Wu et al., 2023) | no | yes | no | - | no |
| Tip-Adapter (Zhang et al., 2022), Treff (Liang et al., 2023) | yes | yes (fixed residual) | no | no (one weight) | no |
| PALM (Hanif et al., 2024) | yes (learned prompts) | yes | no | no | no |
| DAS (2026), noise-robust zero-shot CLAP | no | yes | yes | text side only | no |
| Research project (noise-augmented cache) | yes | yes (fixed) | synthetic noise | no | no |
| **This project** | yes | yes | **unseen real noise, 2 datasets** | **yes: per clip, from an estimate of its noise level** | **yes** |

**Novelty statement.**
1. *Unresolved:* few-shot audio-text adapters are built and tested on clean audio and combine the text and the
   example evidence with one fixed weight; noise-robust CLAP work does not use the user's examples.
2. *Developed here:* a training-free few-shot system that (a) adds noisy copies of the user's examples,
   (b) fuses text evidence (zero-shot) and audio evidence (a probe on the examples) with a weight that depends on
   an estimate of how noisy the input clip is, learned without labels from the noisy copies, and (c) backs off to
   text for sounds without examples.
3. *Why multimodal:* the text gives a prior for every class (even with one or zero examples) and the examples adapt
   to the place and its noise; each covers a failure of the other (Section 5.3).
4. *Test:* paired comparisons against the reference, the unimodal alternatives and the fixed-weight fusion, under
   unseen real noise, incomplete recordings and wrong labels / missing classes / wrong names.

## 3. Modalities, data and access

| Modality | Source | Representation | Role |
|---|---|---|---|
| Audio (input and examples) | ESC-50 (2000 clips, 50 classes), UrbanSound8K (8732 clips, 10 classes) | 48 kHz mono, frozen LAION-CLAP `630k-audioset-best` audio encoder, 512-d | the clip to classify; the K examples per class |
| Text | class names in the prompt "This is a sound of {name}." | frozen CLAP text encoder, 512-d | defines every class, also without examples |
| Background noise (data, not a modality) | DEMAND: 4 environments for testing, 4 *other* environments for augmentation | channel 1, 48 kHz, mixed at a set SNR | corrupts test clips / makes noisy copies of the examples |

Training-time and deployment inputs are the same: class names + K examples (+ their noisy copies, made
automatically). Only the fusion weights, the probe and the noise estimator are fitted; CLAP stays frozen.
All datasets are public research datasets (CC BY-NC / CC BY-SA) and are downloaded by the code, not redistributed.
The demo processes recordings locally and stores nothing.

## 4. Method

```
            class names ──► CLAP text encoder ──► zero-shot  p_text(y|x) ─────────────┐
                                                                                       ├─► (1-w(x))·log p_text + w(x)·log p_audio ─► class
 examples + noisy copies ─► CLAP audio enc. ─► logistic-regression probe p_audio(y|x) ┘          ▲
                                         └──► ridge regressor (SNR of the copies) ──► n(x) ──► w(x) = w_clean + (w_noisy - w_clean)·n(x)
 test clip x ─────────────► CLAP audio enc. ──► (all three above)
```

* `w_clean`, `w_noisy`, the probe's `C` and every baseline's settings are chosen on the validation fold
  (clean validation clips + their noisy copies). The test noise is never used for any choice.
* Classes without examples: the probe distribution is completed with the zero-shot distribution (back-off).
* Code: `src/methods.py` (method), `src/evaluate.py` (all systems and experiments).

## 5. Experimental protocol and evaluations

Official folds; test fold *f*, validation fold *f*+1, examples drawn from the other folds; 3 seeds per fold
(15 runs on ESC-50, 30 on UrbanSound8K); K = 1, 4, 16. Noise is deterministic per (dataset, clip, condition).
Paired differences with 95% t-intervals and the number of runs that improved.

| Required evaluation | How it is done here | Output |
|---|---|---|
| Simple reference system | zero-shot CLAP; Tip-Adapter with clean examples | `RESULTS.md` §1 |
| Unimodal alternatives | text only (zero-shot); audio only (cache, probe) | §1, §2 |
| Ablation of the contribution | fixed vs noise-aware weight; with / without noisy copies; real vs white copies; probe vs cache fusion | §2 |
| Missing, corrupted, conflicting inputs | corrupted: unseen real noise, white noise. Missing: half of the frames lost, recording cut after 1 s, 30% of classes without examples. Conflicting: 30% wrong example labels, 30% prompts naming another class | §1, §3 |
| Quality and resources | encoder latency (GPU batch 1 / batched, CPU), peak memory; adapter tuning time, scoring time, stored values | §4, `resources_encoder.json` |
| Failure analysis | hardest classes, confusions, which modality is right when they disagree, noise-estimator behaviour | §5 |

## 6. Results

Full tables: `results/RESULTS.md`; discussion: `report/Hasirci_YZM5110_Practical.pdf`.
Accuracy (%) under unseen real noise, mean over 4 environments and 4 SNRs:

| System | ESC-50 K=4 | ESC-50 K=16 | UrbanSound8K K=4 | UrbanSound8K K=16 |
|---|---|---|---|---|
| Text only (zero-shot) | 83.5 | 83.5 | 71.0 | 71.0 |
| Audio only (probe) | 88.6 | 90.4 | 72.5 | 78.8 |
| Reference (Tip-Adapter, clean) | 87.7 | 88.5 | 73.1 | 75.9 |
| Full system (noise-aware fusion) | 89.5 | 90.5 | 74.6 | 79.0 |

* The system beats the reference for K = 4 and 16, not for K = 1.
* With 30% wrong labels or 30% of classes without examples (K = 4), audio only drops to 50-66%; fusion stays at 72-87%.
* **Negative result:** the per-clip noise estimate does not explain the gain. Shuffling it between clips gives the same
  accuracy, and a constant weight tuned on a 0.01 grid is as good or better (`src/controls.py`, `results/tables/control_*.csv`).

## Running it

### Requirements

* Python 3.11, NVIDIA GPU recommended for the embedding stage (RTX 3080: ~25 ms per clip at batch 1); the
  evaluation and report stages run on any CPU.
* Disk: ~12 GB for UrbanSound8K, DEMAND and caches. External services: Hugging Face (CLAP checkpoint),
  Zenodo (UrbanSound8K, DEMAND), GitHub (ESC-50). Checkpoint hashes are recorded in `results/checkpoints.json`;
  if a service changes or removes a file, the saved embeddings in `results/embeddings/esc50` still reproduce the
  ESC-50 tables.

If the research repository is next to this one, its virtual environment, ESC-50 copy, CLAP checkpoint and
ESC-50 embeddings are re-used (paths at the top of `configs/default.yaml`):

```
D:\GithubRepos\
  clap-noise-robustness\   research project (data/, checkpoints/, results/embeddings/, .venv/)
  clap-real-noise\         this repository
```

### Small runnable example (no GPU)

```powershell
python -m tests.test_synthetic                            # whole pipeline on fake data, ~1 min, no downloads
python run.py --stage eval report --dataset esc50         # all ESC-50 tables from the saved embeddings, CPU, ~10 min
```

### Full evaluation

```powershell
cd D:\GithubRepos\clap-real-noise
..\clap-noise-robustness\.venv\Scripts\Activate.ps1      # or: new venv + pip install -r requirements.txt

python run.py --stage all --dataset esc50      # ~15 min on an RTX 3080 (+ DEMAND download)
python run.py --stage all --dataset us8k       # ~60 min incl. UrbanSound8K download and resampling
python -m src.controls                         # control for the noise-aware weight (CPU, a few minutes)
python run.py --stage report                   # results/RESULTS.md, results/tables, results/figures
python run.py --smoke --dataset esc50          # 5-minute end-to-end check of the real pipeline -> results_smoke/
```

Without the research repository: `pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url
https://download.pytorch.org/whl/cu121`, then `pip install -r requirements.txt`; ESC-50 and the checkpoint are then
downloaded into this repository. If a Zenodo download is slow, download the files in a browser and place them as
`data/UrbanSound8K.tar.gz` and `data/DEMAND/<ENV>_48k.zip`.

### Demo

```powershell
pip install -r requirements-demo.txt
python demo/app.py            # opens http://127.0.0.1:7860
```

* *ESC-50 under noise*: pick a clip, cut it or drop frames, add white, pink or real noise, and compare text only,
  audio only, the reference and the proposed system; the page shows the estimated noise level and the text weight.
* *Teach your own sounds*: name 2-4 sounds, upload 1-5 recordings of each, test a new recording; a misleading
  name shows the conflicting-text case.
* Recording as a fallback for a live demo: `demo/demo_recording.mp4` (ESC-50 tab) and
  `demo/demo_own_sounds.mp4` (own recordings; the files are in `demo/own_sounds/`: takes 1-3 teach, 4-5 test).
  The videos show successful cases only; failure cases are in the report, Section 7.

## Repository layout

```
run.py                  entry point (stages data/embed/eval/report, --dataset, --smoke)
configs/default.yaml    every setting, seed and path
src/methods.py          proposed method: noise estimator, noise-aware fusion, back-off; fixed fusion; audio cache
src/evaluate.py         all systems, stress tests, timings, per-clip predictions
src/controls.py         control experiment for the noise-aware weight
report/                 LaTeX source, make_tables.py (python -m report.make_tables), final PDF
src/report.py           RESULTS.md, tables/*.csv, figures/*.png
src/datasets.py         ESC-50, UrbanSound8K, DEMAND: download, 48 kHz caches, folds
src/realnoise.py        real/white noise, incomplete recordings, repeat-padding
src/embed_stage.py      CLAP embeddings for every condition, encoder latency and memory
src/data.py, noise.py, embed.py, fewshot.py   shared code from the research project
demo/app.py             Gradio demo
tests/test_synthetic.py CPU-only end-to-end test with a fake model and fake data
results/                saved results (environment.json pins versions, GPU and git commit)
```

## Licences

* Code: MIT (see `LICENSE`).
* ESC-50 (Piczak, 2015): CC BY-NC 3.0, <https://github.com/karolpiczak/ESC-50>.
* UrbanSound8K (Salamon, Jacoby and Bello, 2014): CC BY-NC 3.0, <https://zenodo.org/record/1203745>.
* DEMAND (Thiemann, Ito and Vincent, 2013): <https://zenodo.org/records/1227121>.
* LAION-CLAP code and checkpoints: <https://github.com/LAION-AI/CLAP>, <https://huggingface.co/lukewys/laion_clap>.

## AI-use disclosure

I chose the problem and the direction of the project, wrote the related work and the text of this report, and built the demo. I ran the main experiments on my own computer. Claude (Anthropic) was used to design and write the experiment and table code, to run the control experiment in from my saved embeddings, and to review my draft—flagging areas that needed revision and helping refine the English translation of certain sentences. I am responsible for all claims and citations in this report.
