import base64
import io
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps

# Same class order as the training notebook
CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
NAMES = {
    "nv": "Melanocytic nevus (mole)",
    "mel": "Melanoma",
    "bkl": "Benign keratosis-like lesion",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "vasc": "Vascular lesion",
    "df": "Dermatofibroma",
}
ABOUT = {
    "nv": "A common mole. Usually harmless, but any change in size, shape or colour should be checked.",
    "mel": "A serious skin cancer. Early diagnosis matters a lot.",
    "bkl": "A non-cancerous growth that can look similar to more serious lesions.",
    "bcc": "A common skin cancer that usually grows slowly and needs treatment.",
    "akiec": "Sun-related precancer or very early cancer that needs medical care.",
    "vasc": "A lesion made of blood vessels, usually benign.",
    "df": "A small, firm, usually harmless skin nodule.",
}
CONCERNING = ["mel", "bcc", "akiec"]
MODEL_PATH = Path(__file__).parent / "dermabalance.onnx"

st.set_page_config(page_title="DermaBalance", page_icon="🔬", layout="centered")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
html, body, [class*="css"], h1, h2, h3 {font-family:'Sora',sans-serif;}
.lens {width:250px;height:250px;border-radius:50%;object-fit:cover;display:block;margin:auto;
       border:10px solid #152B2E;box-shadow:0 0 0 4px #7FB8B4;}
.cap {text-align:center;margin:.8rem 0;font-size:.85rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


def infer(arr):
    """arr: 224x224x3 floats in 0..1. Same ImageNet normalisation as training."""
    x = (arr - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    logits = load_model().run(["logits"], {"image": x})[0][0]
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def read_image(data):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return np.asarray(img.resize((224, 224)), dtype=np.float32) / 255


@st.cache_data(show_spinner=False)
def analyze(data):
    """Run the model on 8 rotated/flipped views and average them."""
    arr = read_image(data)
    views = [np.rot90(a, k) for a in (arr, arr[:, ::-1]) for k in range(4)]
    return np.array([infer(v) for v in views])


@st.cache_data(show_spinner=False)
def heatmap(data, target):
    """Occlusion map: hide one patch at a time and measure how much the score drops."""
    arr = read_image(data)
    base = infer(arr)[target]
    heat, hits = np.zeros((224, 224)), np.zeros((224, 224))
    fill = arr.mean(axis=(0, 1))
    for y in range(0, 177, 22):
        for x in range(0, 177, 22):
            hidden = arr.copy()
            hidden[y:y + 48, x:x + 48] = fill
            heat[y:y + 48, x:x + 48] += max(base - infer(hidden)[target], 0)
            hits[y:y + 48, x:x + 48] += 1
    heat /= np.maximum(hits, 1)
    return heat / heat.max() if heat.max() > 0.01 else None


def quality_issues(arr):
    gray = arr @ np.array([0.299, 0.587, 0.114])
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
           + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    issues = []
    if gray.mean() < 0.25:
        issues.append("The image is very dark.")
    if gray.mean() > 0.85:
        issues.append("The image is very bright.")
    if lap.var() < 0.0002:
        issues.append("The image may be blurry.")
    return issues


def to_uri(arr):
    buf = io.BytesIO()
    Image.fromarray((arr * 255).astype(np.uint8)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def lens(arr, caption):
    st.markdown(f'<img class="lens" src="{to_uri(arr)}" alt="{caption}">'
                f'<div class="cap">{caption}</div>', unsafe_allow_html=True)


st.title("🔬 DermaBalance")
st.write("A second look at dermoscopic images, showing how sure the model is and where it looked.")
st.warning("Student project only. This is NOT a medical diagnosis. Please see a doctor about any skin concern.")

file = st.file_uploader("Upload a dermoscopic image", type=["jpg", "jpeg", "png"])
if not file:
    st.info("Upload a close-up, well-lit, sharp image of a single lesion to start.")
    st.stop()

data = file.getvalue()
arr = read_image(data)
for issue in quality_issues(arr):
    st.warning(f"{issue} The result may be unreliable, so try another photo.")

with st.spinner("Checking 8 views of your image..."):
    runs = analyze(data)
probs = runs.mean(axis=0)
best = int(probs.argmax())
code = CLASSES[best]
agree = int((runs.argmax(axis=1) == best).sum())
concern = float(sum(probs[CLASSES.index(c)] for c in CONCERNING))
unsure = probs[best] < 0.6 or agree < 7

if concern >= 0.3:
    advice = "Please get this checked by a dermatologist soon."
elif unsure:
    advice = "The model is not sure. Ask a dermatologist to look at it."
else:
    advice = "This does not rule out a problem. See a doctor if it changes, itches or bleeds."

result, where, scores = st.tabs(["Result", "Where the model looked", "All scores"])

with result:
    lens(arr, "Your image")
    st.subheader(NAMES[code])
    st.write(ABOUT[code])
    a, b = st.columns(2)
    a.metric("Model score", f"{probs[best]:.1%}")
    b.metric("Views that agree", f"{agree} of 8")
    st.progress(min(concern, 1.0), text=f"Combined score for cancer or precancer classes: {concern:.1%}")
    (st.error if concern >= 0.3 else st.warning if unsure else st.info)(advice)

with where:
    if st.toggle("Show attention map"):
        with st.spinner("Hiding parts of the image one by one..."):
            heat = heatmap(data, best)
        if heat is None:
            st.info("No single area changed the score much, so there is nothing to highlight.")
        else:
            strength = st.slider("Highlight strength", 0.0, 1.0, 0.7)
            alpha = (heat * strength)[..., None]
            lens(arr * (1 - alpha) + np.array([1.0, 0.15, 0.1]) * alpha,
                 f"Red areas mattered most for “{NAMES[code]}”")
            st.caption("If the red is on hair, a ruler or the border instead of the lesion, "
                       "do not trust the result.")

with scores:
    for i in probs.argsort()[::-1]:
        st.progress(float(probs[i]), text=f"{NAMES[CLASSES[i]]}: {probs[i]:.1%}")

rows = "".join(f"<tr><td>{NAMES[CLASSES[i]]}</td><td>{probs[i]:.1%}</td></tr>"
               for i in probs.argsort()[::-1])
report = f"""<meta charset="utf-8"><body style="font-family:sans-serif;max-width:600px;margin:auto">
<h1>DermaBalance report</h1><p>{datetime.now():%d %b %Y, %H:%M}</p>
<img src="{to_uri(arr)}" width="224">
<h2>{NAMES[code]} ({probs[best]:.1%})</h2><p>{agree} of 8 views agree. {advice}</p>
<table border="1" cellpadding="6">{rows}</table>
<p><b>Student project. Not a medical diagnosis.</b></p></body>"""
st.download_button("Download report for your doctor", report, "dermabalance_report.html", "text/html")
