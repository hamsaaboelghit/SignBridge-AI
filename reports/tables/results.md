## Main results — SI protocol (our test = official SI Dev, 1,500 videos)

| Model | Input | Val WER (5-fold CV) | Test WER (mean ± std, 5 models) | Test WER (5-fold ensemble) | SER | Precision | Recall | F1 | Params (M) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ours: Pose+RGB + BiLSTM (augment, velocity, canonical_hand) | Pose+RGB | 83.40 ± 0.00 (1 folds) | pending (still training) | - | - | - | - | - | - | this work |
| Ours: Pose + BiLSTM | Pose | 58.11 ± 9.73 (5 folds) | **70.77 ± 5.00** | - | 90.36 | 40.88 | 32.03 | 35.92 | 3.82 | this work |
| Ours: Pose + BiLSTM (augment, velocity, canonical_hand) | Pose | 40.28 ± 10.47 (5 folds) | **57.45 ± 5.67** | 57.24 | 79.48 | 55.25 | 44.87 | 49.52 | 3.87 | this work |
| Ours: Pose + Transformer (augment, velocity, canonical_hand) | Pose | 34.84 ± 9.91 (5 folds) | **52.96 ± 5.56** | 53.52 | 83.72 | 86.15 | 48.72 | 62.15 | 2.58 | this work |
| CorrNet+ | RGB | - | 40.10 | - | - | - | - | - | - | paper, Table 3 |
| TLP | RGB | - | 55.87 | - | - | - | - | - | - | paper, Table 3 |
| MSLR-Pose | Pose | - | 58.48 | - | - | - | - | - | - | paper, Table 3 |
| VIPL-SLP | Pose | - | 69.10 | - | - | - | - | - | - | paper, Table 3 |
| SlowFastSign | RGB | - | 70.36 | - | - | - | - | - | - | paper, Table 3 |
| Swin-MSTP | RGB | - | 84.61 | - | - | - | - | - | - | paper, Table 3 |
| USTM | RGB | - | 85.00 | - | - | - | - | - | - | paper, Table 3 |

WER: lower is better. Paper models are single runs trained end-to-end; ours use cached features (6 GB GPU) and report mean ± std over 5 fold models.
