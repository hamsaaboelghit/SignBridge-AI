"""
SignBridge-AI - Demo app (Streamlit).

Run from the project root (with .venv active):
  streamlit run src/app/streamlit_app.py
While training is using the GPU, run the app on CPU instead:
  CUDA_VISIBLE_DEVICES="" streamlit run src/app/streamlit_app.py
Then open http://localhost:8501 in your Windows browser.
"""

import csv
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import streamlit as st  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from inference.pipeline import (ROOT, VIDEO_TYPES, Recognizer, available_models,  # noqa: E402
                                sentence_metrics, validate_video)

DATA = ROOT / "data" / "raw" / "isharah-selfi"
TEST_CSV = ROOT / "data" / "splits" / "SI_cv5" / "test.csv"

st.set_page_config(page_title="SignBridge-AI", page_icon="🤟", layout="centered")
st.title("SignBridge-AI")
st.caption("Continuous Saudi Sign Language recognition (Isharah-Selfie) — video → gloss sequence")


@st.cache_resource(show_spinner="Loading model...")
def get_recognizer(fold_dir):
    return Recognizer(fold_dir)


@st.cache_data
def test_rows():
    if not TEST_CSV.exists():
        return []
    with open(TEST_CSV, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


models = available_models()
if not models:
    st.error("No trained model found in experiments/runs/. Train a model first (src/training/train_cslr.py).")
    st.stop()

with st.sidebar:
    st.header("Model")
    names = list(models)
    default = next((i for i, n in enumerate(names) if models[n][2] == "rgb"), 0)
    run = st.selectbox("Trained model", names, index=default)
    fold_dir, val_wer, feats = models[run]
    st.write(f"Input features: **{feats}**")
    st.write(f"Fold used: **{fold_dir.name}** (best validation WER {val_wer:.2f}%)")
    st.caption("Best fold is chosen by validation WER only — the test set is never used for selection.")

rec = get_recognizer(str(fold_dir))
tab_upload, tab_test = st.tabs(["Upload a video", "Try a test-set video"])

with tab_upload:
    if feats != "rgb":
        st.info("Uploaded videos need an **RGB** model. Choose an `rgb_...` model in the sidebar "
                "(pose for new videos would need the exact landmark set used by the dataset).")
    up = st.file_uploader("Selfie video of one signed sentence", type=VIDEO_TYPES)
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
            tmp.write(up.read())
            path = tmp.name
        ok, msg, info = validate_video(path)
        st.video(path)
        st.write(info)
        if not ok:
            st.error(msg)
        elif feats != "rgb":
            st.warning("Select an RGB model to recognise uploaded videos.")
        else:
            with st.spinner("Recognising..."):
                try:
                    glosses, timing = rec.predict_video(path)
                    st.subheader("Recognised glosses")
                    st.markdown(f"<div dir='rtl' style='font-size:1.6rem'>{' '.join(glosses) or '—'}</div>",
                                unsafe_allow_html=True)
                    st.caption(f"Timing: {timing}")
                except Exception as e:  # show the error instead of crashing the app
                    st.error(f"Recognition failed: {e}")
        os.unlink(path)

with tab_test:
    rows = test_rows()
    if not rows:
        st.warning("test.csv not found - run src/data/make_cv_splits.py first.")
    else:
        sid = st.selectbox("Test sample", [r["sample_id"] for r in rows])
        r = next(x for x in rows if x["sample_id"] == sid)
        vpath = DATA / r["video_relpath"]
        if vpath.exists():
            st.video(str(vpath))
        if st.button("Recognise", type="primary"):
            try:
                glosses, timing = rec.predict_dataset_sample(sid)
                ref = r["gloss"].split()
                m = sentence_metrics(ref, glosses)
                c1, c2 = st.columns(2)
                c1.markdown("**Reference glosses**")
                c1.markdown(f"<div dir='rtl' style='font-size:1.4rem'>{r['gloss']}</div>", unsafe_allow_html=True)
                c2.markdown("**Predicted glosses**")
                c2.markdown(f"<div dir='rtl' style='font-size:1.4rem'>{' '.join(glosses) or '—'}</div>",
                            unsafe_allow_html=True)
                st.markdown("**Arabic sentence (reference)**")
                st.markdown(f"<div dir='rtl' style='font-size:1.2rem'>{r['sentence']}</div>", unsafe_allow_html=True)
                st.metric("Sentence WER", f"{m['WER']:.1f}%")
                st.caption(f"Timing: {timing}")
            except Exception as e:
                st.error(f"Recognition failed: {e}")

st.divider()
st.caption("Research demo. Dataset: Isharah-Selfie (non-commercial research licence). "
           "Do not publish signer videos.")
