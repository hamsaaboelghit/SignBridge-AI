# Error analysis — pose_bilstm (test set, 5 fold models pooled)

## Recall by training frequency

| Occurrences in train | Glosses | Test tokens | Recall (%) |
| --- | --- | --- | --- |
| 1–4 | 156 | 1550 | 26.6 |
| 5–9 | 202 | 1860 | 24.6 |
| 10–19 | 181 | 2685 | 26.0 |
| 20–49 | 177 | 5475 | 24.2 |
| 50–99 | 54 | 4325 | 27.7 |
| 100–∞ | 43 | 11130 | 40.0 |

## Most frequent substitutions (reference → predicted)

| Reference | Predicted | Count |
| --- | --- | --- |
| اريد | دواء | 37 |
| لا | طياره | 36 |
| سوال | سبب | 29 |
| سوال | طلب | 19 |
| سوال | لا_يوجد | 19 |
| اشاره | سوال | 18 |
| مال | سياره | 18 |
| دراسه | لا_يوجد | 16 |
| انا | اريد | 16 |
| انا | دفع | 12 |
| مساء | صباح | 11 |
| مشكله | مكان | 11 |
| سوال | اشاره | 11 |
| انت | اشاره | 11 |
| اريد | اذن | 10 |

## Most often deleted glosses

| Gloss | Deleted | Seen in test | Train frequency |
| --- | --- | --- | --- |
| سوال | 327 | 1610 | 1224 |
| انا | 227 | 815 | 463 |
| انت | 177 | 440 | 220 |
| خاص | 177 | 480 | 722 |
| اريد | 172 | 1030 | 750 |
| اشاره | 141 | 415 | 230 |
| دواء | 131 | 340 | 378 |
| يوجد | 126 | 355 | 516 |
| مال | 113 | 390 | 318 |
| م | 94 | 240 | 276 |

## Most often inserted glosses

| Gloss | Inserted | Train frequency |
| --- | --- | --- |
| انا | 32 | 463 |
| اشاره | 27 | 230 |
| سبب | 20 | 125 |
| سوال | 19 | 1224 |
| انت | 19 | 220 |
| خاص | 18 | 722 |
| دواء | 17 | 378 |
| طياره | 17 | 210 |
| شخص | 17 | 134 |
| محاضره | 15 | 109 |

## WER by sentence length

| Glosses in sentence | WER (%) | Reference glosses |
| --- | --- | --- |
| 1 | 115.0 | 20 |
| 2 | 80.6 | 2850 |
| 3 | 64.6 | 8985 |
| 4 | 67.8 | 6460 |
| 5 | 73.4 | 3775 |
| 6 | 76.8 | 2100 |
| 7 | 72.5 | 910 |
| 8+ | 82.0 | 1925 |

## WER by test signer

| Signer | WER (%) | Reference glosses | Seen in training? |
| --- | --- | --- | --- |
| 03 | 79.7 | 7965 | no |
| 05 | 71.7 | 10730 | no |
| 08 | 61.0 | 8330 | yes (official split overlap) |
