<div align="center">

# 🤟 SignBridge-AI

**Continuous Saudi Sign Language Recognition from smartphone selfie videos**

*Video → gloss sequence, trained with CTC on the Isharah-Selfie dataset*

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)
![Task](https://img.shields.io/badge/Task-CSLR-green)
![Status](https://img.shields.io/badge/Status-In%20progress-yellow)

</div>

---

## Overview

Deaf signers increasingly communicate through the phone they already hold. **SignBridge-AI** recognises
continuous Saudi Sign Language (SSL) from short **selfie videos** and outputs the sequence of signed glosses.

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

| Model | Input | Test WER (%) ↓ | Paper (SI Dev) |
| --- | --- | --- | --- |
| CorrNet+ *(paper)* | RGB | — | 40.10 |
| MSLR-Pose *(paper)* | Pose | — | 58.48 |
| VIPL-SLP *(paper)* | Pose | — | 69.10 |
| **Ours — Pose + BiLSTM** | Pose | *in progress* | — |
| **Ours — RGB + BiLSTM** | RGB | *in progress* | — |
| **Ours — Pose + RGB + BiLSTM** | Both | *planned* | — |

Final numbers (mean ± std over 5 folds, and 5-fold ensemble) are written to
`experiments/runs/<run>/test_summary.json` and reported in [`reports/report_draft.md`](reports/report_draft.md).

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
│   ├── evaluation/    metrics.py, evaluate_cslr.py
│   ├── inference/     pipeline.py
│   └── app/           streamlit_app.py   (demo)
├── experiments/runs/  configs, training histories, metrics (weights are git-ignored)
├── reports/           report draft and figures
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
python src/training/train_cslr.py --features pose --fold 0 --augment --velocity --canonical-hand

# 4. Final test evaluation (all folds + 5-fold ensemble) — run once per finished model
python src/evaluation/evaluate_cslr.py --run pose_bilstm

# 5. Demo app → http://localhost:8501
streamlit run src/app/streamlit_app.py
```

---

## Reproducibility

- Fixed seed (42); every run saves its full `config.json` and `history.csv`.
- Model selection uses **validation folds only**; the test set is evaluated once per final model.
- Splits are generated by a script and verified (no video or train/validation signer overlap).
- Exact package versions in `requirements-lock.txt`.

## Known limitations

- The official SI test files were not available, so the official SI dev set serves as our test set.
- The official SI split is not fully signer-disjoint (signer 08 appears in train and dev).
- RGB features come from a frozen ImageNet CNN (6 GB GPU), not an end-to-end video network.

---

## Citation

If you use this work, please cite the dataset paper:

```
Isharah-Selfie: Smartphone selfie dataset for continuous Saudi Sign Language
recognition and translation. arXiv:2610.33200, 2026.
```

## Team

AI303 Neural Networks project — *team members and roles to be added.*
