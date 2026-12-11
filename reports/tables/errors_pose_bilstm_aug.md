# Error analysis — pose_bilstm_aug (test set, 5 fold models pooled)

## Recall by training frequency

| Occurrences in train | Glosses | Test tokens | Recall (%) |
| --- | --- | --- | --- |
| 1–4 | 156 | 1550 | 41.8 |
| 5–9 | 202 | 1860 | 39.4 |
| 10–19 | 181 | 2685 | 38.5 |
| 20–49 | 177 | 5475 | 37.9 |
| 50–99 | 54 | 4325 | 43.2 |
| 100–∞ | 43 | 11130 | 51.0 |

## Most frequent substitutions (reference → predicted)

| Reference | Predicted | Count |
| --- | --- | --- |
| لا | طياره | 41 |
| اريد | دواء | 39 |
| مال | سياره | 22 |
| سوال | طلب | 18 |
| اشاره | يجب | 18 |
| انا | اريد | 16 |
| سوال | سبب | 14 |
| هو | ا | 14 |
| اشاره | سوال | 14 |
| مشكله | مكان | 13 |
| سوال | رقم | 11 |
| كتابه | سياره | 11 |
| منخفض | انخفاض | 11 |
| اختبار | سياره | 10 |
| توصيل | الان | 10 |

## Most often deleted glosses

| Gloss | Deleted | Seen in test | Train frequency |
| --- | --- | --- | --- |
| سوال | 300 | 1610 | 1224 |
| انا | 214 | 815 | 463 |
| خاص | 156 | 480 | 722 |
| انت | 146 | 440 | 220 |
| اشاره | 140 | 415 | 230 |
| اريد | 133 | 1030 | 750 |
| يوجد | 120 | 355 | 516 |
| مال | 97 | 390 | 318 |
| دواء | 80 | 340 | 378 |
| ا | 67 | 220 | 299 |

## Most often inserted glosses

| Gloss | Inserted | Train frequency |
| --- | --- | --- |
| دواء | 27 | 378 |
| انا | 20 | 463 |
| شخص | 17 | 134 |
| مال | 16 | 318 |
| اشاره | 15 | 230 |
| يوجد | 15 | 516 |
| خاص | 14 | 722 |
| انت | 14 | 220 |
| سوال | 14 | 1224 |
| سبب | 12 | 125 |

## WER by sentence length

| Glosses in sentence | WER (%) | Reference glosses |
| --- | --- | --- |
| 1 | 65.0 | 20 |
| 2 | 59.3 | 2850 |
| 3 | 51.7 | 8985 |
| 4 | 55.4 | 6460 |
| 5 | 59.6 | 3775 |
| 6 | 66.2 | 2100 |
| 7 | 62.7 | 910 |
| 8+ | 72.2 | 1925 |

## WER by test signer

| Signer | WER (%) | Reference glosses | Seen in training? |
| --- | --- | --- | --- |
| 03 | 66.7 | 7965 | no |
| 05 | 59.6 | 10730 | no |
| 08 | 45.8 | 8330 | yes (official split overlap) |
