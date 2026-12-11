# Error analysis — pose_transformer_aug (test set, 5 fold models pooled)

## Recall by training frequency

| Occurrences in train | Glosses | Test tokens | Recall (%) |
| --- | --- | --- | --- |
| 1–4 | 156 | 1550 | 38.8 |
| 5–9 | 202 | 1860 | 36.5 |
| 10–19 | 181 | 2685 | 39.6 |
| 20–49 | 177 | 5475 | 45.4 |
| 50–99 | 54 | 4325 | 50.5 |
| 100–∞ | 43 | 11130 | 54.2 |

## Most frequent substitutions (reference → predicted)

| Reference | Predicted | Count |
| --- | --- | --- |
| الان | اليوم | 12 |
| سوال | رقم | 11 |
| طلاق | مكان | 9 |
| سوال | استفهام | 9 |
| خير | نظيف | 8 |
| مشكله | مكان | 7 |
| زحمه | سياره | 7 |
| سوال | طلب | 7 |
| كلام | شخص | 7 |
| انت | اشاره | 6 |
| توصيل | زياده | 6 |
| تاريخ | سوال | 6 |
| مفيد | قطره | 5 |
| قراءه | كريم | 5 |
| قف | شاهد | 5 |

## Most often deleted glosses

| Gloss | Deleted | Seen in test | Train frequency |
| --- | --- | --- | --- |
| سوال | 622 | 1610 | 1224 |
| خاص | 274 | 480 | 722 |
| مال | 268 | 390 | 318 |
| انا | 258 | 815 | 463 |
| انت | 258 | 440 | 220 |
| اشاره | 249 | 415 | 230 |
| سياره | 139 | 275 | 248 |
| يوجد | 137 | 355 | 516 |
| بطاقه | 124 | 140 | 116 |
| اريد | 122 | 1030 | 750 |

## Most often inserted glosses

| Gloss | Inserted | Train frequency |
| --- | --- | --- |
| انا | 14 | 463 |
| دوره | 11 | 12 |
| دواء | 10 | 378 |
| خاص | 7 | 722 |
| مختبر | 6 | 17 |
| حقيبه | 6 | 122 |
| تبديل | 6 | 77 |
| سياره | 6 | 248 |
| انت | 6 | 220 |
| رقم | 6 | 101 |

## WER by sentence length

| Glosses in sentence | WER (%) | Reference glosses |
| --- | --- | --- |
| 1 | 30.0 | 20 |
| 2 | 53.1 | 2850 |
| 3 | 49.8 | 8985 |
| 4 | 49.2 | 6460 |
| 5 | 56.2 | 3775 |
| 6 | 58.0 | 2100 |
| 7 | 57.1 | 910 |
| 8+ | 66.4 | 1925 |

## WER by test signer

| Signer | WER (%) | Reference glosses | Seen in training? |
| --- | --- | --- | --- |
| 03 | 60.8 | 7965 | no |
| 05 | 56.4 | 10730 | no |
| 08 | 41.0 | 8330 | yes (official split overlap) |
