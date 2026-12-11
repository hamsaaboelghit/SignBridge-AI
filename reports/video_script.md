# SignBridge-AI — Demo video script (≈ 4 minutes)

**Recording:** screen recording with voice (Windows: `Win + Alt + R` with Xbox Game Bar, or OBS Studio).
**Resolution:** 1920×1080. **Language of narration:** English. Speak slowly; ~130 words per minute.
**Before recording:** open (1) the presentation in Present mode, (2) VS Code with the project, (3) a WSL terminal in the project folder, (4) the Streamlit app already loaded at http://localhost:8501 with the best model selected, (5) the GitHub page of the project.

| # | Time | On screen | Narration |
| --- | --- | --- | --- |
| 1 | 0:00–0:20 | Presentation, title slide | “Hello, we are team SignBridge-AI. Our project recognises continuous Arabic Sign Language from smartphone selfie videos, using the Isharah-Selfie dataset published in 2026.” |
| 2 | 0:20–0:45 | Slide “Problem” | “A signer holds the phone in one hand and signs with the other, so the model must read a whole sentence of signs with one hand often missing, and it must work for people it has never seen.” |
| 3 | 0:45–1:10 | Slide “Dataset” then “Splits” | “The dataset has 8,997 videos, 16 signers and 960 sign classes. We train on 80 percent, split into five folds by signer, and test on the official 1,500-video set, the same videos as the paper’s Dev column.” |
| 4 | 1:10–1:35 | Slide “Model architecture” | “Each video becomes MediaPipe pose keypoints, normalised to the shoulders. A temporal convolution captures short movements, a Transformer reads the whole sentence, and CTC learns the alignment without frame labels.” |
| 5 | 1:35–1:55 | VS Code: `src/models/cslr.py`, then terminal running `bash scripts/status.sh` | “Everything is written in TensorFlow. This screen shows our training status: every fold, its best validation error, and its test result.” |
| 6 | 1:55–2:50 | **Streamlit app**, tab “Try a test-set video” | “Here is the working system. I choose a test video from a signer the model never saw… press Recognise… The left side is the true gloss sequence, the right side is our prediction, and below is the Arabic sentence.” *(show 2–3 clips: one fully correct, one with a small error; read the WER of each clip)* |
| 7 | 2:50–3:25 | Slide “Results” (comparison chart) | “On the 1,500 test videos, a single Transformer reaches 42 percent word error rate. Combining ten models brings it to 36.6, already better than the paper’s best model, CorrNet+, at 40.1. Adding a gloss language model gives our final result: 27.25 percent. We note that in this protocol every test sentence also appears in training, which helps the language model.” |
| 8 | 3:25–3:45 | Slide “Error analysis” | “Three ideas made the difference. Pose augmentation removed over-fitting. The Transformer beat the BiLSTM with fewer parameters. A blank penalty and a gloss language model, both tuned on validation only, recovered signs the model was dropping. The hardest cases are still unseen signers and rare signs, and image features did not generalise. We explain why in the report.” |
| 9 | 3:45–4:00 | GitHub page, README | “All code, results and the report are on GitHub. Thank you.” |

**Do not show:** the raw dataset folders or long sequences of signer faces (dataset licence: research use only).
