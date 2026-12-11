<div align="center">

# 🤟 SignBridge-AI

**Continuous Arabic Sign Language Recognition from smartphone selfie videos**

*Video → gloss sequence, trained with CTC on the Isharah-Selfie dataset*

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)
![Task](https://img.shields.io/badge/Task-CSLR-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

</div>

---

## Overview

Deaf signers increasingly communicate through the phone they already hold. **SignBridge-AI** recognises
continuous Arabic Sign Language (ArSL) from short **selfie videos** and outputs the sequence of signed glosses.

The project is built on the **Isharah-Selfie** benchmark (arXiv 2610.33200, 2026) and compares our
TensorFlow models with the paper's reported baselines under the same **Signer-Independent (SI)** protocol.

**Why it is hard:** signing is mostly one-handed (the other hand holds the phone), hands are missing in many
frames, framing is close, the camera moves, and test signers are never seen during training.

---

## Pipeline

```
selfie video (.mp4)
   ├── RGB branch : decode → 30 fps → 224×224 → EfficientNetB0 (ImageNet, frozen) → (T, 1280)
   └── Pose branch: MediaPipe Holistic keypoints (87 pts) → shoulder-centred normalisation
                    + hand-present flags → (T, 176)
          ↓  (one stream or both, concatenated per frame)
   LayerNorm → Dense(256) → 2× [Conv1D(k=5) + BN + ReLU + MaxPool]   (T → T/4)
          ↓
   2× BiLSTM(256)   or   Transformer encoder
          ↓
   Dense(961) → CTC loss / greedy CTC decoding → gloss sequence
```

---

## Results

Evaluation follows the paper's metric (**WER**, lower is better) plus SER, substitution/deletion/insertion
rates, precision, recall, F1, parameters and inference time. Our test set is the **official SI dev set
(1,500 videos)**, so numbers are comparable with the paper's *Dev* column.

### Test set (SI Dev, 1,500 videos)

| Model | Input | Test WER (%) ↓ | Source |
| --- | --- | --- | --- |
| **Ours — 10-model Transformer ensemble + blank penalty + gloss LM (beam search)** | Pose | **27.25** | this work |
| **Ours — single Transformer + blank penalty + gloss LM (chosen by validation)** | Pose | **34.65** | this work |
| **Ours — 10-model Transformer ensemble + blank penalty, no LM** | Pose | **36.63** | this work |
| CorrNet+ | RGB | 40.10 | paper |
| Ours — single Transformer + blank penalty, no LM (fold 0, chosen by validation) | Pose | 42.07 | this work |
| **Ours — Transformer + aug + blank penalty (mean of 5 folds)** | Pose | **45.45 ± 5.96** | this work |
| Ours — Transformer + aug (mean of 5 folds) | Pose | 52.96 ± 5.56 | this work |
| TLP | RGB | 55.87 | paper |
| Ours — BiLSTM + aug (mean of 5 folds) | Pose | 57.45 ± 5.67 | this work |
| MSLR-Pose | Pose | 58.48 | paper |
| VIPL-SLP | Pose | 69.10 | paper |
| SlowFastSign | RGB | 70.36 | paper |
| Ours — baseline BiLSTM (mean of 5 folds) | Pose | 70.77 ± 5.00 | this work |
| Swin-MSTP | RGB | 84.61 | paper |
| USTM | RGB | 85.00 | paper |

![WER comparison](reports/figures/wer_comparison_final.png)

Final system (10 Transformers, two seeds × 5 folds, + gloss bigram LM, beam 8):
- **Metrics:** WER 27.25, SER 53.13, substitution / deletion / insertion 6.92 / 14.43 / 5.90, precision 85.98, recall 78.65, F1 82.15.
- **Size and speed:** each Transformer has 2.58 M parameters and runs in about 15 ms per video.
- **Tuning:** the blank penalty *b*, the LM weight α (0.5) and the length bonus β (2.0) are all chosen on the **validation** folds. For tuning, the LM is built from each fold's training split. The test set is never used for any choice.
- **Caveat:** under the SI protocol every test sentence also occurs in training, which favours the LM. The like-for-like comparison with the paper (no LM) is 36.63.

### What we learned

- **Pose augmentation fixes over-fitting.** Rotation, scaling, shifting, speed change, a velocity input and
  mirroring the dominant hand to the right removed the train/validation loss gap. Test WER fell from 70.77
  to 57.45.
- **The Transformer beats the BiLSTM** on all 5 folds (test 52.96 vs 57.45) with 33% fewer parameters.
  Its errors are almost all deletions: precision is 86%.
- **A blank penalty fixes the deletions.** Subtracting a constant from the CTC blank's log-probability,
  tuned on validation, cut WER by 7.5 points. It also makes the 5-fold ensemble work: 53.52 → 38.50.
- **A gloss language model adds the most at the end.** A bigram LM with beam search (α, β tuned on validation)
  takes the 10-model ensemble from 36.63 to 27.25 and a single model from 42.07 to 34.65.
- **Frozen ImageNet RGB features do not generalise to new signers.** This holds alone (3 runs) and when fused
  with pose (validation WER 83.40 vs 21.25 for pose alone). Whole-frame features encode the signer's
  appearance and background rather than the sign.
- **Averaging a BiLSTM and a Transformer breaks CTC** (WER 85.86). Their gloss spikes fall on different frames.
- **The signer matters.** The seen signer gets 41.0 WER; unseen signers get 56.4–60.8.

Full tables and figures: [`reports/tables/results.md`](reports/tables/results.md),
[`reports/figures/`](reports/figures/), [`reports/report.md`](reports/report.md) and the PDF report.

---

## Dataset

**Isharah-Selfie** — 8,997 videos, 12.5 h, 16 signers, 960 glosses, 2,133 Arabic words.

> ⚠️ The dataset is released for **non-commercial research only** under a signed usage agreement.
> It is **not** included in this repository. Place it at `data/raw/isharah-selfi/`.

```
data/raw/isharah-selfi/
├── Group1/ Group2/ Group3/      # <group>/<signer>/<id>.mp4  (256×256)
├── SI/  US/                     # train/dev annotations (.txt, *_info.npy, gloss_dict.npy)
└── pose/pose_data_flat.pkl      # MediaPipe Holistic keypoints, (T, 87, 2)
```

### Splits

| Part | Source | Videos |
| --- | --- | --- |
| Train (80%) — 5 signer-grouped folds | official SI train | 5,997 |
| Test (20%) — never used for tuning | official SI dev | 1,500 |

---

## Project structure

```
SignBridge-AI/
├── src/
│   ├── data/          make_cv_splits.py, inspect_split_videos.py, dataset audits
│   ├── features/      extract_pose_features.py, extract_rgb_features.py
│   ├── models/        cslr.py            (BiLSTM / Transformer + CTC)
│   ├── training/      data.py, train_cslr.py
│   ├── evaluation/    metrics.py, evaluate_cslr.py, tune_blank.py, final_ensemble.py, ensemble_runs.py
│   ├── inference/     pipeline.py
│   ├── analysis/      dataset_stats.py, make_results.py, error_analysis.py
│   └── app/           streamlit_app.py   (demo)
├── scripts/           status.sh (training status), queue_*.sh (job queues)
├── tests/             test_core.py (pytest)
├── experiments/runs/  configs, training histories, metrics (weights are git-ignored)
├── reports/           report (md + PDF), figures, tables, video script
├── requirements.txt   requirements-lock.txt
└── inventory.py       read-only dataset inventory
```

---

## Setup

Tested on **WSL2 Ubuntu**, Python 3.12, NVIDIA RTX 4050 (6 GB).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**GPU on WSL** — TensorFlow needs the pip-installed CUDA libraries on `LD_LIBRARY_PATH`
(add once to `.venv/bin/activate`):

```bash
NV=$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## Usage

Run every command from the project root with `.venv` active.

```bash
# 1. Splits (80/20 + 5 signer-grouped folds)
python src/data/make_cv_splits.py

# 2. Features (computed once, cached in data/features/)
python src/features/extract_pose_features.py          # minutes
python src/features/extract_rgb_features.py           # hours; resumable

# 3. Train one fold  (features: pose | rgb | pose+rgb ; seq: bilstm | transformer)
python src/training/train_cslr.py --features pose --fold 0
python src/training/train_cslr.py --features pose --fold 0 --augment --velocity --canonical-hand \
       --epochs 80 --patience 15 --run-name pose_bilstm_aug
python src/training/train_cslr.py --features pose --seq transformer --lr 5e-4 --fold 0 --augment --velocity \
       --canonical-hand --epochs 80 --patience 15 --run-name pose_transformer_aug
#    add --resume to continue an interrupted run from its last epoch

# 4. Final test evaluation (all folds + 5-fold ensemble) — run once per finished model
python src/evaluation/evaluate_cslr.py --run pose_bilstm

#    blank-penalty decoding (tuned on validation, applied once to test)
python src/evaluation/tune_blank.py --run pose_transformer_aug
#    final: multi-run ensemble + gloss bigram LM beam search (all settings tuned on validation)
python src/evaluation/final_ensemble.py --runs pose_transformer_aug pose_transformer_s7 --name transformer_x2

# 5. Results table and figures (reads every run in experiments/runs/)
python src/analysis/make_results.py
python src/analysis/dataset_stats.py

# 6. Demo app → http://localhost:8501
streamlit run src/app/streamlit_app.py
```

---

## Reproducibility

- Fixed seed (42); every run saves its full `config.json` and `history.csv`.
- Model selection uses **validation folds only**; the test set is evaluated once per final model.
- Splits are generated by a script and verified (no video or train/validation signer overlap).
- Exact package versions in `requirements-lock.txt`.
- Every epoch writes a checkpoint; `--resume` continues an interrupted run.
- Ideas are tried on fold 0 first and kept only if they beat the baseline's validation WER.

## Known limitations

- The official SI test files were not available, so the official SI dev set serves as our test set.
- The official SI split is not fully signer-disjoint (signer 08 appears in train and dev).
- RGB features come from a frozen ImageNet CNN (6 GB GPU), not an end-to-end video network; on their own
  they did not generalise to unseen signers.
- 7.6 GB of RAM in WSL limits how many trainings run at once.

---

## Citation

If you use this work, please cite the dataset paper:

```
A. Abul Hasanaath, M. Aljubran, S. Alyami, M. H. Khan, H. Luqman.
Isharah-Selfie: Continuous Sign Language Recognition Dataset for One-handed Signing. arXiv:2610.33200, 2026.
```

## Team

AI303 Neural Networks project.

| Member | ID | Contributions |
| --- | --- | --- |
| Hamsa Mustafa Aboelghit | 202400350 | Project lead and planning; dataset inventory and audit against the paper (found the missing test files, the sentinel error in the README and the signer-08 overlap); signer-grouped 80/20 split with 5-fold cross-validation; pose data investigation (coordinate system, MediaPipe layout, frame alignment); CSLR model design (temporal convolution + BiLSTM/Transformer + CTC); training pipeline with checkpoint/resume; improvement experiments (augmentation, velocity, dominant-hand mirroring, RGB regularisation and mean subtraction, fusion); GPU setup on WSL |
| Yasmeen Abdelaziz | 202400477 | Pose feature extraction (shoulder-centred normalisation, hand-presence flags, 30 fps resampling); RGB feature extraction with EfficientNetB0; video property inspection (resolution, fps, length); dataset statistics and class-frequency figures |
| Sama Nasser Tawfik | 202402547 | Evaluation metrics (WER, SER, substitution/deletion/insertion rates, precision, recall, F1) with unit tests; final test-set evaluation and 5-fold ensemble; results table and comparison figures against the paper's baselines; error analysis |
| Mona Mohamed Mady | 202402870 | Report writing: dataset description, preprocessing justification, model architecture, training setup, results and discussion; theoretical comparison of architectures; final PDF |
| Filopater Yousuf | 202401546 | Streamlit demo application (video upload, validation, recognition, test-set comparison); inference pipeline shared with training; demo video recording |
| Mariam Ashraf | 202404101 | Presentation slides; README and project documentation (setup, usage, reproducibility); requirements and environment files |
