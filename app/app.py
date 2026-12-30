from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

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
MODEL_PATH = Path(__file__).parent / "dermabalance.onnx"


@st.cache_resource
def load_model():
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


def predict(image):
    # Same preprocessing as training: RGB, 224x224, ImageNet normalisation
    x = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    logits = load_model().run(["logits"], {"image": x})[0][0]
    exp = np.exp(logits - logits.max())
    return (exp / exp.sum()).tolist()


st.title("DermaBalance")
st.write("Upload a dermoscopic skin lesion image to get the model's prediction.")
st.warning("Student project only. This is NOT a medical diagnosis. Please see a doctor about any skin concern.")

file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
if file:
    image = Image.open(file)
    st.image(image, width=300)
    if st.button("Predict"):
        probs = predict(image)
        best = max(range(len(CLASSES)), key=probs.__getitem__)
        st.subheader(f"{NAMES[CLASSES[best]]}: {probs[best]:.1%}")
        st.write("All classes")
        for p, c in sorted(zip(probs, CLASSES), reverse=True):
            st.progress(p, text=f"{NAMES[c]}: {p:.1%}")
