# SignBridge-AI — Continuous Arabic Sign Language Recognition from Selfie Videos

**AI303 Neural Networks — Project Report**

> Every number below is either (a) taken from the Isharah-Selfie paper and labelled *[paper]*, or (b) measured by our code and traceable to a file in `experiments/`.

## Summary

We reproduce the continuous sign language recognition (CSLR) task of the 2026 Isharah-Selfie paper: a Deaf signer records a sentence in Arabic Sign Language with the phone in one hand, and the system outputs the sequence of signs (glosses). We follow the paper's signer-independent protocol, so every test signer is unseen or almost unseen.

- **Data.** 7,497 videos; 960 gloss classes. The official SI train set is our 80% (5 signer-grouped folds); the official SI dev set (1,500 videos) is our 20% test set.
- **Model.** Normalised MediaPipe pose (176 features per frame) → temporal convolutions → BiLSTM or Transformer → CTC. It trains on a 6 GB laptop GPU.
- **Results (test WER, lower is better).**
  - The baseline pose BiLSTM gets **70.77 ± 5.00**.
  - Pose augmentation, velocity input and dominant-hand mirroring bring the BiLSTM to **57.45 ± 5.67**.
  - A Transformer with the same input gets **52.96 ± 5.56**, with 2.58 M parameters.
  - A blank penalty tuned on validation reduces this to **45.45 ± 5.96**, and the 5-fold ensemble to **38.50** (Section 8.5).
  - The final system ensembles 10 Transformers (two random seeds × 5 folds) and decodes with a gloss bigram language model, using beam search tuned on validation. It reaches **27.25** test WER, and **34.65** for a single model (Section 8.7).
- **Against the paper.** On the same 1,500 test videos (SI Dev):
  - **Without a language model,** our 10-model Transformer ensemble (36.63) is already better than the best model in the paper, CorrNet+ (40.10). Our single models (45–46) are better than both pose models (MSLR-Pose 58.48, VIPL-SLP 69.10) and four of the five RGB models.
  - **With the language model,** we are clearly below all reported numbers. However, every test sentence of this protocol also appears in training, which favours an LM (Section 8.7).
- **Negative results.**
  - Frozen ImageNet RGB features, alone or fused with pose, do not generalise to new signers.
  - Averaging the frame outputs of a BiLSTM and a Transformer breaks CTC decoding.

  Both findings are explained in the report.

---

## 1. Paper and team information

| Item | Value |
| --- | --- |
| Paper | Isharah-Selfie: Continuous Sign Language Recognition Dataset for One-handed Signing |
| Authors | Ahmed Abul Hasanaath, Murtadha Aljubran, Sarah Alyami, Muhammad Haris Khan, Hamzah Luqman (KFUPM, MBZUAI, Imam Abdulrahman Bin Faisal University) |
| Year / link | 2026 — arXiv 2610.33200v2 (4 Nov 2026) |
| Societal problem | Everyday communication between Deaf signers and hearing people, using the phone the signer already holds |
| Team | 6 members — see table below |
| Framework | TensorFlow 2.21 / Keras 3 (course requirement) |
| Hardware | NVIDIA RTX 4050 Laptop GPU (6 GB), 7.6 GB RAM, WSL2 Ubuntu |
| Code | https://github.com/hamsaaboelghit/SignBridge-AI |

| Member | ID | Contributions |
| --- | --- | --- |
| Hamsa Mustafa Aboelghit | 202400350 | Project lead and planning; dataset inventory and audit against the paper (found the missing test files, the sentinel error in the README and the signer-08 overlap); signer-grouped 80/20 split with 5-fold cross-validation; pose data investigation (coordinate system, MediaPipe layout, frame alignment); CSLR model design (temporal convolution + BiLSTM/Transformer + CTC); training pipeline with checkpoint/resume; improvement experiments (augmentation, velocity, dominant-hand mirroring, RGB regularisation and mean subtraction, fusion); GPU setup on WSL |
| Yasmeen Abdelaziz | 202400477 | Pose feature extraction (shoulder-centred normalisation, hand-presence flags, 30 fps resampling); RGB feature extraction with EfficientNetB0; video property inspection (resolution, fps, length); dataset statistics and class-frequency figures |
| Sama Nasser Tawfik | 202402547 | Evaluation metrics (WER, SER, substitution/deletion/insertion rates, precision, recall, F1) with unit tests; final test-set evaluation and 5-fold ensemble; results table and comparison figures against the paper's baselines; error analysis |
| Mona Mohamed Mady | 202402870 | Report writing: dataset description, preprocessing justification, model architecture, training setup, results and discussion; theoretical comparison of architectures; final PDF |
| Filopater Yousuf | 202401546 | Streamlit demo application (video upload, validation, recognition, test-set comparison); inference pipeline shared with training; demo video recording |
| Mariam Ashraf | 202404101 | Presentation slides; README and project documentation (setup, usage, reproducibility); requirements and environment files |

**Language.** Arabic Sign Language (ArSL).

**Task.** Continuous Sign Language Recognition (CSLR): given a video of one signed sentence, output the sequence of glosses (sign-level labels). No frame-level boundaries are given, so the model is trained with Connectionist Temporal Classification (CTC) and evaluated with Word Error Rate (WER), exactly as in the paper.

---

## 2. Dataset description

**Source.** Isharah-Selfie, released with the paper under a non-commercial research licence (signed usage agreement). Raw data is not redistributed in our repository.

| Property | Value | Source |
| --- | --- | --- |
| Videos | 8,997 | *[paper]*, confirmed by our split files |
| Duration | 12.5 h | *[paper]* |
| Signers | 16 (8 Deaf, 6 hearing, 2 hard-of-hearing) | *[paper]* |
| Gloss vocabulary (classes) | 960 glosses (+1 CTC blank = 961 outputs) | `gloss_dict.npy` (paper reports 961, which includes the blank) |
| Arabic word vocabulary | 2,133 | *[paper]* |
| Data types | RGB video (`.mp4`, 256×256), 2D pose keypoints (MediaPipe Holistic, 87 points), gloss sequence, Arabic sentence | our inspection |
| Frame rate | Mixed: 30 fps (≈45%), 60 fps (≈26%), others 29.5–31.6 | `inspect_split_videos.py`, 200 random videos |
| Clip length | 1.8–13.3 s (median 4.8 s); 78–456 frames | same |
| Glosses per sentence | mean 3.99, max 15 (fold-0 train) | `train_cslr.py` data check |

**Pose layout (87 points):** 0–24 upper body (first 25 MediaPipe Pose landmarks), 25–45 left hand, 46–66 right hand, 67–86 lips; missing points are stored as 0.

---

## 3. Data splits and cross-validation design

We use the paper's **Signer-Independent (SI)** protocol. The official SI test files are not included in our copy of the dataset, so we treat the official SI *dev* set as our held-out **test** set (results are therefore comparable with the paper's **Dev** column).

| Part | Source | Videos | Share | Signers |
| --- | --- | --- | --- | --- |
| Train (80%) | official SI train | 5,997 | 80.0% | 08, 10, 11, 12, 13, 14, 15, 18, 19, 20, 21 |
| Test (20%) | official SI dev | 1,500 | 20.0% | 03, 05, 08 |

The 80% part is split into **5 folds grouped by signer** (a signer is never in both training and validation of the same fold). Folds are balanced greedily by number of videos.

| Fold | Validation signers | Train videos | Validation videos |
| --- | --- | --- | --- |
| 0 | 18, 21 | 4,949 | 1,048 |
| 1 | 08, 19 | 4,509 | 1,488 |
| 2 | 10, 13 | 4,994 | 1,003 |
| 3 | 14, 20 | 4,994 | 1,003 |
| 4 | 11, 12, 15 | 4,542 | 1,455 |

Checks performed (`src/data/make_cv_splits.py`): no video appears in both train and test; every validation gloss appears in its fold's training data; all 7,497 videos exist on disk.

**Rule:** model selection and tuning use only the validation folds; the test set is evaluated once per final model.

**Samples per class.** The 960 gloss classes are strongly long-tailed (`src/analysis/dataset_stats.py`; full list in `reports/tables/gloss_counts.csv`).

| Statistic | Train (80%) | Test (20%) |
| --- | --- | --- |
| Videos | 5997 | 1500 |
| Signers | 11 | 3 |
| Gloss tokens | 24165 | 5405 |
| Distinct glosses (classes present) | 960 | 813 |
| Distinct gloss sentences | 1478 | 1075 |
| Test sentences also in train | — | 1075 of 1075 |
| Glosses per sentence (mean / max) | 4.03 / 15 | 3.60 / 15 |
| Occurrences per gloss (min / median / max) | 2 / 10 / 1224 | — |
| Glosses seen < 5 times in train | 156 | — |
| Test glosses never seen in train | — | 0 |
| Share of tokens from top 10 glosses | 21.5% | — |

Most frequent glosses in train: سوال (1224), اريد (750), خاص (722), يوجد (516), انا (463), دواء (378), مال (318), ا (299), م (276), سياره (248)

Key observations:

- Every test sentence also appears in training (1,075 of 1,075): the SI protocol tests **new signers**, not new sentences.
- All test glosses are seen in training, but 156 glosses occur fewer than 5 times, so rare signs are hard to learn.
- The 10 most frequent glosses make up about a fifth of all gloss tokens.

![Samples per class](figures/gloss_frequency.png)
![Rank-frequency](figures/gloss_rank_frequency.png)
![Sentence length](figures/sentence_length.png)
![Videos per signer](figures/signer_videos.png)


---

## 4. Dataset challenges and preprocessing justification

| Challenge (evidence) | Effect | Our preprocessing |
| --- | --- | --- |
| Mostly one-handed signing (phone held in the other hand); hands missing in most frames *[paper: no hand in 31.6% of frames]* | Many keypoints are 0; model must not read 0 as a position | Keep missing points at exactly 0 and add two binary "hand present" features per frame |
| Pose coordinates are in the **original recording resolution**, not the 256×256 video (100% of points fall outside 256×256; max x ≈ 1,300, max y ≈ 2,700) | Absolute coordinates differ between devices (480p–4K) | Normalise every frame: origin = midpoint of shoulders, unit = shoulder width. This removes resolution, position and signer-camera distance |
| Mixed frame rates (30 and 60 fps) | Same sign spans 2× more frames in 60 fps videos | Resample all videos to 30 fps (keep every 2nd frame of 60 fps videos); pose and RGB use identical frame indices |
| Variable length (41–633 frames at 30 fps) | Batches need padding | Pad per batch; lengths passed to the model; CTC uses true lengths |
| Hand-held camera, close framing, varied backgrounds and lighting | Hard visual domain | Frozen ImageNet EfficientNetB0 features (robust generic visual features), plus pose stream that ignores background |
| Small GPU (6 GB) | End-to-end video CNN training is not feasible | Features computed once and cached (`data/features/`), temporal model trained on cached features |
| Dataset README states the last annotation entry is a sentinel | Following it would delete 1 real sample per split | Verified against the `.txt` files: it is a real sample; kept |

**Pose features:** (T, 176) = 87×(x, y) normalised + 2 hand flags.
**RGB features:** (T, 1280) = EfficientNetB0 (ImageNet, frozen) global-average-pooled, input 224×224.

---

## 5. Model architecture

All models share the same structure; only the input features and the sequence module change.

```
input features (B, T, D)        D = 176 (pose) | 1280 (RGB) | 1456 (pose+RGB)
→ LayerNorm → Dropout(0.1) → Dense(256, ReLU)
→ [Conv1D(256, k=5) → BatchNorm → ReLU → MaxPool(2) → Dropout(0.3)] × 2      T → T/4
→ sequence module:
     BiLSTM:       2 × Bidirectional LSTM(256)  (+Dropout 0.3)      → (B, T/4, 512)
     Transformer:  2 × [pre-LN multi-head attention (4 heads) + FFN(1024)], sinusoidal positions
→ Dense(961) logits  (960 glosses + CTC blank at index 0)
→ CTC loss (training) / greedy CTC decoding (inference)
```

| Component | Why |
| --- | --- |
| Temporal convolutions + pooling | Capture short local motion and reduce sequence length 4× (faster, better CTC alignment); 0 of the training videos become too short for CTC |
| BiLSTM | Uses past and future context of each sign; the standard temporal module in CTC-based CSLR baselines |
| CTC | Learns alignment between frames and glosses without frame-level labels |

**Optional input flags (used in the improved models):**

- `velocity` appends frame-to-frame differences of the features, which doubles the input dimension.
- `center` subtracts each video's mean feature (used for RGB).
- `canonical_hand` mirrors a video when the left hand is dominant, so every signer appears right-handed.

**Parameters (counted by `evaluate_cslr.py`):**

| Model | Parameters |
| --- | --- |
| Pose + BiLSTM | 3.82 M |
| Pose + BiLSTM with velocity input | 3.87 M |
| Pose + Transformer with velocity input | **2.58 M** |

---

## 6. Training setup and hyper-parameters

| Hyper-parameter | Value |
| --- | --- |
| Optimiser | Adam, gradient clipping (norm 1.0) |
| Learning rate | 1e-3 (BiLSTM) / 5e-4 (Transformer), cosine decay to 5e-5 |
| Batch size | 32 |
| Max epochs / early stopping | baseline 60 / patience 12; improved models 80 / patience 15, on validation WER |
| Hidden size | 256 (BiLSTM output 512; Transformer d = 256, 4 heads, FFN 1024, 2 layers) |
| Dropout | input 0.1, blocks 0.3 |
| Augmentation (improved models) | rotation ±15°, scale 0.85–1.15, shift ±0.1 shoulder widths, speed 0.8–1.2× |
| Model selection | best validation WER per fold |
| Seed | 42 |
| Decoding | greedy (best path), repeats merged, blanks removed; optional blank penalty b tuned on validation (Section 8.5) |
| Training time | ≈70–110 s per epoch on the RTX 4050; ≈2 h per fold for 80 epochs |

---

## 7. Evaluation metrics

All metrics come from one Levenshtein alignment between reference and predicted gloss sequences (C = correct, S = substitutions, D = deletions, I = insertions, N = reference glosses). Implemented and unit-tested in `src/evaluation/metrics.py`.

| Metric | Formula | Meaning |
| --- | --- | --- |
| WER (main, as in the paper) | (S + D + I) / N | Edit operations needed per reference gloss; lower is better |
| SER | sentences with ≥1 error / sentences | Share of sentences not perfectly recognised |
| Substitution / deletion / insertion rates | S/N, D/N, I/N | Which kind of error dominates |
| Precision | C / (C + S + I) | Of the glosses we output, how many are right |
| Recall | C / N | Of the true glosses, how many we recovered |
| F1 | 2PR / (P + R) | Balance of precision and recall |
| Parameters, inference time | count, ms per video | Efficiency |

---

## 8. Results

### 8.1 Cross-validation (validation folds, WER %)

| Fold | Validation signers | Baseline BiLSTM | BiLSTM + aug | Transformer + aug |
| --- | --- | --- | --- | --- |
| 0 | 18, 21 | 43.03 | 22.93 | **21.25** |
| 1 | 08, 19 | 56.65 | 45.73 | **37.63** |
| 2 | 10, 13 | 64.73 | 35.01 | **31.93** |
| 3 | 14, 20 | 54.39 | 44.27 | **31.79** |
| 4 | 11, 12, 15 | 71.74 | 53.46 | **51.61** |
| **Mean ± std** | | 58.11 ± 9.73 | 40.28 ± 10.47 | **34.84 ± 9.91** |

"+ aug" means pose augmentation, velocity input and dominant-hand mirroring (Section 8.3).

**Observations.**

- The Transformer has the best validation WER on every fold.
- The spread across folds (about 30 points) shows that accuracy depends strongly on which signers are unseen. Fold 4, whose validation set holds three signers, is always the hardest.

### 8.2 Test set (official SI dev, 1,500 videos)

| Metric (mean ± std over 5 fold models) | Baseline BiLSTM | BiLSTM + aug | Transformer + aug |
| --- | --- | --- | --- |
| **WER** | 70.77 ± 5.00 | 57.45 ± 5.67 | **52.96 ± 5.56** |
| SER | 90.36 ± 3.22 | **79.48 ± 4.69** | 83.72 ± 4.43 |
| Substitution rate | 43.61 | 34.01 | **5.99** |
| Deletion rate | 24.36 | **21.12** | 45.29 |
| Insertion rate | 2.80 | 2.32 | **1.69** |
| Precision | 40.88 | 55.25 | **86.15** |
| Recall | 32.03 | 44.87 | **48.72** |
| F1 | 35.92 | 49.52 | **62.15** |
| Parameters | 3.82 M | 3.87 M | **2.58 M** |
| Inference (ms per video, incl. loading) | 26.0 | **11.9** | 15.2 |
| 5-fold ensemble WER | — | 57.24 | 53.52 |

The 26.0 ms of the baseline was measured while other trainings were running, so it is not directly comparable with the other two.

**Test WER per fold:**

| Fold | Baseline BiLSTM | BiLSTM + aug | Transformer + aug |
| --- | --- | --- | --- |
| 0 | 63.59 | 52.08 | 49.92 |
| 1 | 76.89 | 67.33 | 61.76 |
| 2 | 70.49 | 52.41 | 49.27 |
| 3 | 67.25 | 55.62 | **46.83** |
| 4 | 75.63 | 59.83 | 57.04 |

Selecting one model by validation WER gives fold 0, with a test WER of **49.92** for the Transformer. Fold 3 is better on test (46.83), but choosing it would use the test set for selection, so we do not report it as our result.

**Observations.**

- **Overall gains.** The improvements cut test WER by 17.8 points: from 70.77 to 52.96.
- **Model size.** The Transformer is better than the BiLSTM while using 33% fewer parameters.
- **Error profiles differ completely.**
  - The BiLSTM's errors are mostly substitutions (it outputs a wrong gloss).
  - The Transformer's errors are almost only deletions (it outputs fewer glosses, but 86% of those it outputs are correct).

  This error profile motivates the blank-penalty decoding in Section 8.5.
- **Fold 1 is always the worst on test.** All three models score worst on test with fold 1 (76.89, 67.33 and 61.76). Fold 1 is the only fold whose training data excludes signer 08, and signer 08 also makes up a third of the test set. This independently confirms the signer-08 overlap that we found in the official split (Section 10).
- **Ensembles do not help without a fix.** Plain averaging of the 5 fold models gives no gain (57.24 vs 57.45; 53.52 vs 52.96). With a blank penalty they do (Sections 8.5 and 8.6).

### 8.3 Improvement experiments

Each idea was tried on fold 0 first and kept only if it improved validation WER over the baseline (43.03%). The kept ideas were then trained on all 5 folds.

| Run | Change | Result | Decision |
| --- | --- | --- | --- |
| pose_bilstm (baseline) | — | val 58.11 ± 9.73, test 70.77 | reference |
| pose_bilstm_aug | rotation ±15°, scale 0.85–1.15, shift ±0.1, speed 0.8–1.2×, velocity input, dominant hand mirrored to the right | fold 0 val 43.03 → **22.93**; the train/val loss gap is removed; test 57.45 | **kept** |
| pose_transformer_aug | same input, BiLSTM replaced by a 2-layer Transformer, lr 5e-4 | fold 0 val **21.25**; best on all 5 folds; test **52.96** | **kept (final model)** |
| rgb_bilstm | frozen EfficientNetB0 features | val loss did not decrease (≈26) while train loss fell; stopped at epoch 6 | dropped |
| rgb_bilstm_reg | + input dropout 0.3, block dropout 0.4, AdamW, speed augmentation | val loss rose from 25 to 30 by epoch 13 | dropped |
| rgb_bilstm_center | + subtract each video's mean feature, velocity input | no improvement in validation loss | dropped |
| fusion_bilstm_aug | pose + RGB concatenated (1,456 + velocity), input dropout 0.3, centring, augmentation | fold 0 best val **83.40** (epoch 61; early stopped at 76); train loss 0.46 vs val loss 29 | dropped |

**Why RGB and fusion fail.** An ImageNet descriptor of the whole 224×224 frame mostly encodes the signer's face, clothes and room. The model therefore memorises training signers: train loss falls to almost zero while validation loss rises. When pose and RGB are concatenated, the network still prefers the easier RGB shortcut, so fusion (83.40) is far worse than pose alone (21.25) on the same fold. This matches the theory in Section 9.2(a).

![Training curves — Transformer + aug](figures/curves_pose_transformer_aug.png)
![Training curves — fusion](figures/curves_fusion_bilstm_aug.png)

### 8.4 Error analysis (test set, 5 fold models pooled)

Produced by `src/analysis/error_analysis.py`. Full tables are in `reports/tables/errors_<run>.md`.

| Finding | Baseline BiLSTM | Transformer + aug |
| --- | --- | --- |
| WER on signer 08 (seen in training) | 61.0 | **41.0** |
| WER on signer 05 (unseen) | 71.7 | **56.4** |
| WER on signer 03 (unseen) | 79.7 | **60.8** |
| Recall, glosses with ≥ 100 training examples | 40.0 | **54.2** |
| Recall, glosses with < 10 training examples | 24–28 | **36.5–38.8** |
| WER, 2-gloss sentences | 80.6 | **53.1** |
| WER, 8+ gloss sentences | 82.0 | **66.4** |
| Most deleted gloss | سوال (327 of 1,610) | سوال (622 of 1,610) |
| Most common substitution | اريد → دواء (37) | الان → اليوم (12) |

**Observations.**

- **Gains are spread everywhere.** The improvements help every signer, both frequent and rare glosses, and every sentence length. They are not the result of fitting a few frequent signs.
- **The unseen-signer gap remains.** It is about 15–20 WER points (41.0 on the seen signer vs 56.4–60.8 on unseen ones). This is the core difficulty of the SI protocol.
- **The Transformer's remaining substitutions are meaningful.** They are mostly between related glosses (الان/اليوم "now/today", سوال/استفهام "question/inquiry"). The baseline confused unrelated glosses (اريد/دواء "want/medicine").
- **Short frequent signs are dropped.** The most frequent glosses (سوال, انا, انت, خاص) are deleted most often. These signs are short and often made with a partly hidden hand, so the Transformer prefers to output a blank.

![Recall by training frequency — Transformer + aug](figures/recall_vs_freq_pose_transformer_aug.png)

### 8.5 Blank-penalty decoding

A CTC model emits a "blank" in most frames. When it is unsure, it keeps the blank, which turns into a deletion. Our Transformer has 45% deletions but 86% precision, so it is too cautious.

**Method.** At decoding we subtract a constant *b* from the blank's log-probability before the greedy argmax.

- *b* is a decoding hyper-parameter. For each fold it is chosen on that fold's **validation** set from a grid of 0 to 6 in steps of 0.25.
- The test set is then decoded once with that value.
- Nothing is retrained. Code: `src/evaluation/tune_blank.py`.

**Transformer + aug:**

| Fold | Chosen *b* | Val WER, b = 0 | Val WER, chosen b | Test WER, b = 0 | Test WER, chosen b |
| --- | --- | --- | --- | --- | --- |
| 0 | 1.75 | 21.25 | 16.60 | 49.92 | **42.07** |
| 1 | 1.75 | 37.63 | 34.67 | 61.76 | **55.67** |
| 2 | 2.50 | 31.93 | 24.75 | 49.27 | **41.00** |
| 3 | 2.00 | 31.79 | 27.42 | 46.83 | **39.85** |
| 4 | 2.25 | 51.61 | 44.36 | 57.04 | **48.64** |
| **Mean** | | 34.84 | 29.56 | 52.96 ± 5.56 | **45.45 ± 5.96** |
| **5-fold ensemble** (b = 2.00, median of the fold values) | | | | 53.52 | **38.50** |

Error types (mean over folds), without → with the penalty:

- deletions fall from 45.29 to 26.85;
- substitutions rise from 5.99 to 11.52;
- insertions rise from 1.69 to 7.08.

**All metrics of the final Transformer models (test set):**

| Metric | Single models, no penalty | Single models + penalty | Ensemble + penalty |
| --- | --- | --- | --- |
| **WER** | 52.96 ± 5.56 | 45.45 ± 5.96 | **38.50** |
| SER | 83.72 | 78.56 | **74.20** |
| Substitution / deletion / insertion | 5.99 / 45.29 / 1.69 | 11.52 / 26.85 / 7.08 | 9.34 / 19.17 / 9.99 |
| Precision | **86.15** | 76.65 | 78.71 |
| Recall | 48.72 | 61.63 | **71.49** |
| F1 | 62.15 | 68.26 | **74.93** |
| Parameters | 2.58 M | 2.58 M | 5 × 2.58 M |

The penalty trades a little precision for a large gain in recall, so F1 rises from 62.15 to 68.26 for single models and to 74.93 for the ensemble.

**BiLSTM + aug (for comparison):**

| | Mean of 5 folds | 5-fold ensemble |
| --- | --- | --- |
| Without penalty | 57.45 ± 5.67 | 57.24 |
| With penalty | 57.35 ± 5.85 | 63.87 (b = 1.50) |

Chosen *b* per fold: 1.50, 2.00, 4.50, 1.25, 1.50. Error types with the penalty: 15.22 deletions, 36.66 substitutions, 5.47 insertions.

**Observations.**

- **The Transformer gains a lot.** The penalty improves every Transformer fold, on validation and on test, by 6–9 test WER points (mean 52.96 → 45.45). Because *b* was chosen on validation only, this is an honest gain.
- **The BiLSTM gains almost nothing** (57.45 → 57.35), as predicted by its error profile. Its errors are mostly substitutions, which a blank penalty cannot fix.
- **The penalty is what makes the ensemble work.**
  - Averaging the fold models flattens each model's gloss spikes, so the blank wins even more often. That is why the plain ensemble did not help (53.52).
  - With the penalty, the averaged spikes come back above the blank, and the ensemble gets the benefit of 5 models: **38.50**, 7 points better than the mean single model.
  - The same procedure hurts the BiLSTM ensemble (63.87), because its spikes are already high and the penalty adds insertions.
- **Single model chosen by validation.** Fold 0 with the penalty gets **42.07** test WER.

**Caveat (honest reporting).**

- *b* for each fold was chosen on that fold's validation set. The ensemble's *b* (2.00) is the median of these values, fixed before decoding the test set.
- The decision to use an ensemble at all cannot be checked on a held-out validation set, because every validation fold is training data for the other four models.
- For these reasons we report all three numbers:
  - mean of single models: 45.45 ± 5.96;
  - single model chosen by validation: 42.07;
  - ensemble: 38.50.


### 8.6 Ensembles

| Ensemble (average of per-frame softmax) | Test WER |
| --- | --- |
| 5 BiLSTM + aug folds | 57.24 (mean of single folds 57.45) |
| 5 Transformer + aug folds | 53.52 (mean of single folds 52.96) |
| 5 Transformer + aug folds, blank penalty 2.00 | **38.50** (mean of single folds 45.45) |
| 5 BiLSTM + 5 Transformer | **85.86** (deletion rate 85.55%) |

**Why averaging fails for CTC.** A CTC model outputs each gloss as a short spike of 1–2 frames, surrounded by blanks. Each model places its spikes at slightly different frames, and the BiLSTM and the Transformer place them at very different frames. Averaging their probabilities therefore halves every spike, while the blanks around it stay high. The blank then wins almost everywhere, and almost every gloss is deleted. Within one architecture the spikes are only partly misaligned, so the blank penalty can restore them (Section 8.5). Across architectures the misalignment is too large. Combining such models needs sequence-level methods (for example, ROVER voting on the decoded outputs), which we list as future work.

### 8.7 Final decoding: second seed, 10-model ensemble and a gloss language model

**Second seed.** We trained the Transformer + aug configuration a second time on all 5 folds, with a different random seed (`pose_transformer_s7`). With their own validation-tuned blank penalties, these models score close to the first seed.

| Fold | Seed 1: val WER | Seed 1: test WER | Seed 2: val WER | Seed 2: test WER |
| --- | --- | --- | --- | --- |
| 0 | 16.57 | 42.07 | 16.57 | 41.92 |
| 1 | 34.67 | 55.67 | 34.63 | 54.14 |
| 2 | 24.75 | 41.00 | 24.03 | 40.61 |
| 3 | 27.42 | 39.85 | 28.19 | 40.83 |
| 4 | 44.36 | 48.68 | 42.73 | 45.37 |

All values use greedy decoding with the blank penalty.

**Gloss language model.** CTC decoding has no notion of which glosses usually follow each other. We therefore added the following (code: `src/evaluation/final_ensemble.py`):
- a **bigram language model** over glosses, with add-0.1 smoothing;
- **CTC prefix beam search** (beam 8).

Each candidate sequence is scored as:

score = acoustic log-probability + α · LM log-probability + β · length

**How α and β were chosen (validation only):**
- For tuning on fold *k*, the LM is estimated from fold *k*'s **training** split only.
- Every model decodes 300 random videos of its own fold's validation set, and we search a grid of 6 α × 4 β values.
- The test set is decoded once, with an LM estimated from the full 80% training part.

| α \ β (mean validation WER, 10 models) | 0 | 0.5 | 1 | 2 |
| --- | --- | --- | --- | --- |
| 0 (no LM) | 29.79 | 33.03 | 38.93 | 61.42 |
| 0.25 | 25.84 | 25.13 | 25.26 | 29.56 |
| **0.5** | 27.00 | 25.56 | 24.36 | **23.16** |
| 0.75 | 29.71 | 27.94 | 26.25 | 23.57 |
| 1.0 | 32.68 | 30.82 | 28.94 | 25.75 |
| 1.5 | 39.07 | 37.28 | 35.62 | 31.80 |

The chosen values are α = 0.5 and β = 2.0. They lower the mean validation WER from 29.79 to 23.16. A first run with only 7 finished models chose the same values.

**Test results (official SI dev, 1,500 videos):**

| Decoding | Models | Test WER | SER | Sub / Del / Ins | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Greedy + blank penalty, mean of single models | 10 | 45.01 ± 5.55 | — | — | — | — | — |
| Beam + LM, mean of single models | 10 | 37.76 ± 6.05 | — | — | — | — | — |
| Beam + LM, single model chosen by validation (seed 1, fold 0) | 1 | 34.65 | — | — | — | — | — |
| Greedy + blank penalty, ensemble | 10 | 36.63 | 71.00 | 8.66 / 19.57 / 8.40 | 80.80 | 71.77 | 76.01 |
| **Beam + LM, ensemble (final)** | **10** | **27.25** | **53.13** | **6.92 / 14.43 / 5.90** | **85.98** | **78.65** | **82.15** |

**Observations.**
- **The LM helps every model.** It improves every single model by 5–9 WER points (for example, seed-1 fold 0 goes from 42.07 to 34.65).
- **It also helps the ensemble.** The ensemble drops from 36.63 to **27.25**, and fewer than half of the test sentences now contain an error (SER 53.13%).
- **More models help steadily, with diminishing returns.** The greedy ensemble improves from 38.50 (5 models) to 38.09 (7 models) to 36.63 (10 models).

**Important caveat.** In the SI protocol, **every test sentence also occurs in the training set** (Section 3). A gloss LM trained on the training glosses is a standard component of CSLR systems, and it saw no test data. But this protocol favours it strongly, because the test gloss sequences are familiar.
- The paper's numbers in Table 9.1 do not report an LM.
- Our decoding without an LM (36.63 ensemble, 45.01 single models) is the like-for-like comparison.
- On the paper's Unseen-Sentences protocol we would expect a much smaller LM gain.

---

## 9. Comparison with the paper

### 9.1 Numerical (WER %, SI Dev — same 1,500 videos as our test)

| Model | Input | SI Dev WER | Source |
| --- | --- | --- | --- |
| **Ours: 10-model Transformer ensemble + blank penalty + gloss LM (beam search)** | Pose | **27.25** | this work |
| **Ours: single Transformer + blank penalty + gloss LM (chosen by validation)** | Pose | **34.65** | this work |
| **Ours: 10-model Transformer ensemble + blank penalty, greedy (no LM)** | Pose | **36.63** | this work |
| Ours: 5-model Transformer ensemble + blank penalty, greedy (no LM) | Pose | 38.50 | this work |
| CorrNet+ | RGB | 40.10 | *[paper]* |
| **Ours: Transformer + aug + blank penalty, single model chosen by validation (fold 0)** | Pose | **42.07** | this work |
| **Ours: Transformer + aug + blank penalty (mean of 5 folds)** | Pose | **45.45 ± 5.96** | this work |
| Ours: Transformer + aug, no penalty (mean of 5 folds) | Pose | 52.96 ± 5.56 | this work |
| TLP | RGB | 55.87 | *[paper]* |
| Ours: BiLSTM + aug (mean of 5 folds) | Pose | 57.45 ± 5.67 | this work |
| MSLR-Pose | Pose | 58.48 | *[paper]* |
| VIPL-SLP | Pose | 69.10 | *[paper]* |
| SlowFastSign | RGB | 70.36 | *[paper]* |
| Ours: baseline pose BiLSTM (mean of 5 folds) | Pose | 70.77 ± 5.00 | this work |
| Ours: pose + RGB fusion (fold 0, validation only) | Both | 83.40 (val) | this work |
| Swin-MSTP | RGB | 84.61 | *[paper]* |
| USTM | RGB | 85.00 | *[paper]* |


![WER comparison with the paper](figures/wer_comparison_final.png)

**Reading the table.**

- **Against pose models.** Every version of our final model is better than both pose-based models of the paper. Our mean single model without an LM (45.45) is 13 points below MSLR-Pose (58.48).
- **Against the best paper model.** Without a language model, our 10-model ensemble (36.63) is 3.5 points below CorrNet+ (40.10). This compares an ensemble with a single model; our best single model without an LM (42.07) is 2 points behind CorrNet+. A fair statement is that our pose ensemble matches or slightly beats the paper's best RGB model, at a fraction of its compute.
- **With the gloss language model.** We reach 27.25 (ensemble) and 34.65 (single model). The LM uses only training glosses, but this protocol re-uses the training sentences in the test set, so part of this gain would not carry over to unseen sentences (Section 8.7).

**Fairness notes.**

- **Training setup.** The paper trains end-to-end on raw frames with a 48 GB GPU and reports single runs. We train on cached features with a 6 GB GPU and report mean ± std over 5 fold models, each trained on 80% of the training set (one fold is held out for validation).
- **Same test videos.** Our test set is exactly the paper's SI Dev set.

### 9.2 Theoretical comparison of the architectures

All compared models solve the same problem: map a variable-length sequence of frames to a shorter gloss sequence without frame-level labels, using CTC. They differ in **what the input represents** and **how temporal context is modelled**.

**(a) Input representation**

| Aspect | RGB end-to-end (CorrNet+, TLP, SlowFastSign) | Pose (MSLR-Pose, VIPL-SLP, ours) | Frozen RGB features (our RGB runs) |
| --- | --- | --- | --- |
| What reaches the temporal model | Learned visual features, trained on this task | 87 keypoints per frame (hands, body, lips) | 1,280-d ImageNet descriptor of the whole frame |
| Hand shape detail | High: learned from pixels; CorrNet+ adds correlation modules for hand/face motion | Limited to 21 points per hand; lost when the hand is not detected | Diluted: the hand is a small part of a 224×224 frame |
| Signer and background information | Can be learned away during training | Removed by design (no pixels) | Retained and dominant (appearance, clothing, room) |
| Effect of missing hands (no hand in 31.6% of frames) | Small: pixels are still there | Large; we mitigate with hand-presence flags and mirroring | Small |
| Compute | High (CNN trained on every frame) | Very low | Low after one-off feature extraction |

This explains our two main findings. Pose generalises to unseen signers because it carries no appearance information; frozen RGB features fail because the most variable thing in a whole-frame ImageNet descriptor is *who* is signing and *where*, not *what* is signed. End-to-end RGB models (CorrNet+, 40.1% WER) avoid this by learning task-specific features, which needs a GPU far larger than ours.

**(b) Temporal modelling**

| Property | 1D temporal convolution (front end, all our models) | BiLSTM (our baseline) | Transformer encoder (our Exp. 5) | GCN on keypoints (VIPL-SLP original) |
| --- | --- | --- | --- | --- |
| Inductive bias | Locality: short motions over ~5 frames | Sequential order, gating | None beyond positions; learns any pairwise relation | Skeleton graph structure |
| Receptive field | Local (grows with depth; ×4 downsampling) | Whole sequence, in both directions | Whole sequence, in one step | Spatial graph; temporal via convolution |
| Cost per layer for length T | O(T·k·d²) | O(T·d²), sequential | O(T²·d + T·d²), parallel | O(T·V·d²) |
| Data needs | Low | Moderate | Higher (weaker bias) | Moderate |
| Long-range dependencies | Weak | Good, but must pass through every step | Direct | Weak in time |
| Parameters in our setting | ≈0.75 M (with input projection) | ≈2.6 M (model total 3.87 M) | ≈1.6 M (model total 2.58 M) | — |

**Theory vs. our results.**

- **What we expected.** We had about 5,000 training videos and short sentences (about 4 glosses). With so little data, we expected the BiLSTM's sequential bias to be at least as good as a Transformer.
- **What we measured.** The Transformer won on all 5 folds: validation 34.84 vs 40.28, test 52.96 vs 57.45. It did so with fewer parameters.
- **Why the theory did not hold here.** Two things make up for the Transformer's weak inductive bias:
  1. The convolutional front end already supplies locality and shortens the sequence 4×, so attention works on about 40 steps.
  2. Heavy augmentation enlarges the effective data.

  Attention can then directly relate a sign to its neighbours in both directions. This also explains why the Transformer's errors are almost only deletions rather than confusions: when it outputs a gloss, it is usually right (precision 86% vs 55%).

**(c) Why CTC for all models.** CTC sums over all monotonic alignments between frames and glosses, so no frame-level labels are needed, and the decoded sequence length adapts to the video. Its assumption of conditionally independent outputs means it has no language model; beam search with a gloss language model is listed as future work.

## 10. Limitations and future work

**Limitations**

- Official SI test files were not available locally; our test set is the official dev set.
- The official SI split is not fully signer-independent: signer 08 appears in both train (488 videos) and dev (509 videos), although the paper describes the split as signer-disjoint.
- Frozen RGB features cannot adapt to sign-specific hand shapes.
- Every SI test sentence also appears in training, so the gain from the gloss language model is optimistic for new sentences.
- Our best numbers come from an ensemble of 10 models, while the paper reports single models.
- Results come from one machine with limited memory; no large-scale hyper-parameter search.
- Paper inconsistencies noted: SI split sums to 18 signers (paper: 16); SlowFastSign and MSLR-Pose share identical US results.

**Future work (more than one direction)**

1. **Better decoding.**
   - Our bigram LM works for known sentences. Neural or higher-order LMs trained on larger Arabic text corpora would also help with unseen sentences.
   - Sequence-level ensembling (ROVER), instead of the frame-level averaging that failed in Section 8.6.
2. **Richer visual input on a larger GPU.**
   - Fine-tune a CNN end-to-end on hand crops located by the pose keypoints, rather than on the whole frame. This keeps hand-shape detail and removes the background and appearance shortcut.
   - Attention-based fusion of this hand stream with pose.
3. **Signer robustness.**
   - Signer-adversarial training, or per-signer normalisation of the pose.
   - Keypoint dropout to simulate missing hands.
   - Graph convolutions over the hand skeleton.
4. **Translation and new sentences.**
   - Add a gloss-to-Arabic translation step to produce full sentences for hearing users.
   - Evaluate on the paper's Unseen-Sentences protocol, since every test sentence in SI also appears in training.
5. **Other datasets and deployment.**
   - Train the same architecture on another dataset, such as the original Isharah dataset or PHOENIX-2014.
   - Run MediaPipe and the 2.58 M-parameter Transformer on the phone itself (TensorFlow Lite).

---

## 11. Conclusion

We built a complete, reproducible CSLR system for one-handed Arabic Sign Language selfie videos in TensorFlow:

- dataset audit and signer-grouped 80/20 split with 5-fold cross-validation;
- pose and RGB feature extraction;
- CTC models with BiLSTM and Transformer temporal modules;
- eight evaluation metrics, error analysis and a Streamlit demo.

**Results.**

- **Pose features.** Normalising the pose by the shoulders, making the input hand-invariant (mirroring the dominant hand) and augmenting it reduced test WER from 70.77 to 57.45.
- **Transformer.** Replacing the BiLSTM with a Transformer reduced it further, to 52.96, with fewer parameters.
- **Blank penalty.** A blank penalty tuned on validation reduced it to 45.45 (single models) and 38.50 (5-fold ensemble).
- **Final system.** A 10-model ensemble with a validation-tuned gloss bigram LM and beam search reaches **27.25**; a single model with the LM reaches 34.65.
- **Against the paper.** On the same 1,500 test videos, our single models beat every pose-based model and four of the five RGB models in the paper. Without an LM, our ensemble is slightly better than the best one, CorrNet+ (36.63 vs 40.10). All of this trains on a 6 GB laptop GPU.

**Three lessons.**

1. For unseen signers, what the model *cannot* see matters as much as what it sees. Pose hides the signer's appearance and generalises; frozen whole-frame RGB features expose it and over-fit, alone and in fusion.
2. A CTC model's error profile (substitutions vs deletions) should guide decoding. A one-parameter blank penalty, tuned on validation, removed 7.5 WER points from the Transformer and made the ensemble work.
3. Careful data auditing matters. It found the signer-08 overlap in the official split, and the per-fold test results (fold 1 is always the worst) confirmed its effect independently.

The remaining gap between seen and unseen signers (about 15–20 points) shows where future work should go: learned hand-shape features and signer-robust training.
