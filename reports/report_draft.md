# SignBridge-AI — Project Report (Draft)

> Status: draft written while models train. Sections marked **[PENDING]** are filled after the final test evaluation.
> Every number below is either (a) taken from the Isharah-Selfie paper and labelled *[paper]*, or (b) measured by our code and traceable to a file in `experiments/`.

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

**Parameters (estimated from layer sizes; confirmed values come from `evaluate_cslr.py`):** pose + BiLSTM ≈ 3.8 M, RGB + BiLSTM ≈ 4.1 M. *[PENDING: exact counts]*

---

## 6. Training setup and hyper-parameters

| Hyper-parameter | Value |
| --- | --- |
| Optimiser | Adam, gradient clipping (norm 1.0) |
| Learning rate | 1e-3 with cosine decay to 5e-5 |
| Batch size | 32 |
| Max epochs / early stopping | 60 / patience 12 on validation WER |
| Hidden size | 256 (BiLSTM output 512) |
| Dropout | input 0.1, blocks 0.3 |
| Model selection | best validation WER per fold |
| Seed | 42 |
| Decoding | greedy (best path), repeats merged, blanks removed |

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

### 8.1 Cross-validation (validation folds) — pose + BiLSTM

| Fold | Validation signers | Best val WER (%) | Epoch |
| --- | --- | --- | --- |
| 0 | 18, 21 | 43.03 | 52 |
| 1 | 08, 19 | 56.65 | 55 |
| 2 | 10, 13 | 64.73 | 49 |
| 3 | 14, 20 | 54.39 | 59 |
| 4 | 11, 12, 15 | *[PENDING]* | |

Observation: validation WER varies by more than 20 points across folds, i.e. performance depends strongly on which signers are unseen. Training loss falls to ≈1 while validation loss stays ≈8–14, which indicates over-fitting.

### 8.2 Test set (official SI dev, 1,500 videos) — pose + BiLSTM baseline

| Metric | Mean ± std over 5 fold models |
| --- | --- |
| **WER** | **70.77 ± 5.00** |
| SER | 90.36 ± 3.22 |
| Substitution / deletion / insertion rate | 43.61 / 24.36 / 2.80 |
| Precision / Recall / F1 | 40.88 / 32.03 / 35.92 |
| Parameters | 3.82 M |
| Inference time (incl. feature loading) | 26.0 ms per video |

Per fold: 63.59, 76.89, 70.49, 67.25, 75.63. Test WER is higher than validation WER (58.11 ± 9.73) because two of the three test signers (03, 05) are unseen. Most errors are substitutions (a wrong gloss), not insertions.

### 8.3 Improvement experiments (fold 0, validation only)

Each idea is tried on fold 0 first and kept only if its validation WER beats the baseline (43.03%).

| Run | Change | Observation (so far) |
| --- | --- | --- |
| pose_bilstm (baseline) | — | epoch 13: val WER 80.06, val loss 15.5 vs train loss 13.3 |
| pose_bilstm_aug | rotation ±15°, scale 0.85–1.15, shift ±0.1, speed 0.8–1.2×, velocity input, dominant hand mirrored to the right | epoch 13: **val WER 69.75**, val loss 12.1 ≈ train loss 12.2 (over-fitting gap removed) |
| rgb_bilstm | frozen EfficientNetB0 features | val loss did not decrease (≈26) while train loss fell: no generalisation to new signers; stopped at epoch 6 |
| rgb_bilstm_reg | + input dropout 0.3, block dropout 0.4, AdamW 1e-3, speed augmentation | val loss rose 25 → 30 by epoch 13; stopped |
| rgb_bilstm_center | + subtract each video's mean feature, velocity input | *[running]* hypothesis: frame-level ImageNet features encode the signer's appearance and background, which are constant within a video; removing the per-video mean keeps only the motion |

*[PENDING: final test numbers of the best pose, RGB and fusion models; Transformer comparison; 5-fold ensemble]*

---

### 8.4 Error analysis (pose + BiLSTM baseline, test set, 5 fold models pooled)

Produced by `src/analysis/error_analysis.py`; full tables in `reports/tables/errors_pose_bilstm.md`.

| Finding | Evidence |
| --- | --- |
| Seen signer is much easier | Test WER by signer: 08 (also in training, official overlap) **61.0%**; unseen 05 **71.7%**; unseen 03 **79.7%** |
| Frequent glosses are recognised better | Test recall: glosses with ≥100 training examples **40.0%**; all rarer groups **24–28%** |
| Frequent function glosses are often dropped | Most deleted: سوال (327 of 1,610), انا (227 of 815), انت (177 of 440) |
| Confusions are between frequent glosses | Most common substitutions: اريد → دواء (37), لا → طياره (36), سوال → سبب (29), مساء → صباح (11) |
| Short and long sentences are hardest | WER 80.6% for 2-gloss sentences, 64.6% for 3-gloss, 82.0% for 8+ |

The signer-08 result quantifies the cost of unseen signers: about 10–19 WER points. The deletion of very frequent glosses suggests the model drops signs that are short or made with a partly hidden hand.

![Recall by training frequency](figures/recall_vs_freq_pose_bilstm.png)

## 9. Comparison with the paper

### 9.1 Numerical (WER %, SI Dev — same 1,500 videos as our test)

| Model | Input | SI Dev WER | Source |
| --- | --- | --- | --- |
| CorrNet+ | RGB | 40.10 | *[paper]* |
| TLP | RGB | 55.87 | *[paper]* |
| MSLR-Pose | Pose | 58.48 | *[paper]* |
| VIPL-SLP | Pose | 69.10 | *[paper]* |
| SlowFastSign | RGB | 70.36 | *[paper]* |
| Swin-MSTP | RGB | 84.61 | *[paper]* |
| USTM | RGB | 85.00 | *[paper]* |
| **Ours: pose + BiLSTM** | Pose | *[PENDING]* | this work |
| **Ours: RGB + BiLSTM** | RGB | *[PENDING]* | this work |
| **Ours: pose + RGB + BiLSTM** | Both | *[PENDING]* | this work |

Fairness notes: the paper trains end-to-end on raw frames with a 48 GB GPU and reports single runs; we train on frozen features with a 6 GB GPU and report mean ± std over 5 folds.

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
| Parameters in our setting | part of 3.82 M total | ≈2.6 M of 3.82 M | *[PENDING: count]* | — |

Expectation from theory: with ≈5,000 training videos and short sentences (≈4 glosses), the BiLSTM's sequential bias should be at least as good as a Transformer; the Transformer's advantage (direct long-range attention) matters less for 4-gloss sentences. Our fold-0 runs test this: at epoch 6 the Transformer was ahead (77.3% vs 89.5% validation WER), so it learns faster early; the final comparison is *[PENDING]*.

**(c) Why CTC for all models.** CTC sums over all monotonic alignments between frames and glosses, so no frame-level labels are needed, and the decoded sequence length adapts to the video. Its assumption of conditionally independent outputs means it has no language model; beam search with a gloss language model is listed as future work.

## 10. Limitations and future work

**Limitations**
- Official SI test files were not available locally; our test set is the official dev set.
- The official SI split is not fully signer-independent: signer 08 appears in both train (488 videos) and dev (509 videos), although the paper describes the split as signer-disjoint.
- Frozen RGB features cannot adapt to sign-specific hand shapes.
- Results come from one machine with limited memory; no large-scale hyper-parameter search.
- Paper inconsistencies noted: SI split sums to 18 signers (paper: 16); SlowFastSign and MSLR-Pose share identical US results.

**Future work (more than one direction)**
1. Data augmentation for pose (rotation, scaling, speed change, keypoint dropout) to reduce over-fitting.
2. Fine-tuning the CNN end-to-end on a larger GPU.
3. Better fusion of RGB and pose (attention-based fusion instead of concatenation).
4. Beam-search decoding with a gloss language model.
5. Gloss-to-Arabic translation (cascade) and the Unseen-Sentences protocol.
6. Evaluating the same architecture on another dataset (e.g., the original Isharah dataset).
