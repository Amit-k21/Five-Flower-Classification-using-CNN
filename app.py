import os
import requests
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
IMAGE_SIZE = (180, 180)

MODEL_URL = "https://drive.google.com/uc?id=1USCggm4hDmuTW9A5qLj8_A9UZ5uRqU4v"
CLASSES_URL = "https://drive.google.com/uc?id=1EJUOFUOPg0zPQLmnHKZCsuC0FbVkcp_K"

MODEL_PATH = "flower_cnn_model.h5"
CLASSES_PATH = "classes.npy"

GITHUB_URL = "https://github.com/your-username"

FLOWER_EMOJI = {
    "daisy": "🌼",
    "dandelion": "🌿",
    "roses": "🌹",
    "sunflowers": "🌻",
    "tulips": "🌷",
}

# ----------------------------------------------------------------------
# Page setup (must be the first Streamlit call)
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Flower Classification | CNN",
    page_icon="🌼",
    layout="centered",
)


# ----------------------------------------------------------------------
# Helpers (cached so the model loads only once, not on every interaction)
# ----------------------------------------------------------------------
def download_file(url, path):
    if not os.path.exists(path):
        r = requests.get(url, stream=True)
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)


@st.cache_resource(show_spinner="Loading model...")
def load_assets():
    download_file(MODEL_URL, MODEL_PATH)
    download_file(CLASSES_URL, CLASSES_PATH)
    model = load_model(MODEL_PATH)
    classes = np.load(CLASSES_PATH, allow_pickle=True)
    return model, classes


def predict(model, image):
    resized = image.resize(IMAGE_SIZE)
    arr = np.array(resized, dtype="float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return model.predict(arr, verbose=0)[0]


model, classes = load_assets()

# Session state: keeps prediction history across reruns
if "history" not in st.session_state:
    st.session_state.history = []

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.title("🌼 Flower Classification")
    st.caption("Deep Learning Project • CNN Image Classifier")

    st.markdown(
        """
### 📖 About
This app classifies a flower photo into one of **5 categories** using a
Convolutional Neural Network trained from scratch with TensorFlow/Keras.

**Classes:** Daisy · Dandelion · Roses · Sunflowers · Tulips
"""
    )

    st.markdown(
        """
### 🛠️ Tech Stack
- **Python**
- **TensorFlow / Keras** – CNN model
- **NumPy** – array processing
- **Pillow (PIL)** – image handling
- **Pandas** – results table
- **Streamlit** – web app
- **Google Drive** – model hosting
"""
    )

    st.markdown(
        """
### ⚙️ How it works
1. Upload or capture an image
2. Resize to `180 x 180` and normalize
3. CNN outputs class probabilities
4. Top predictions are displayed
"""
    )

    st.divider()
    st.subheader("Settings")
    top_k = st.slider("Top predictions to show", 1, len(classes), 3)
    threshold = st.slider("Low-confidence warning (%)", 0, 100, 60)

    st.divider()
    st.markdown(f"[❤️ Made with love | GitHub]({GITHUB_URL})")

# ----------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------
st.title("🌸 Flower Classification using CNN")
st.markdown(
    "Upload a flower photo (or use your camera) and the model will "
    "predict which flower it is **instantly**."
)

tab_upload, tab_camera = st.tabs(["📁 Upload Image", "📷 Use Camera"])

with tab_upload:
    uploaded = st.file_uploader(
        "🌼 Upload a Flower Image",
        type=["jpg", "jpeg", "png", "webp"],
    )

with tab_camera:
    camera = st.camera_input("Take a picture of a flower")

# Camera photo takes priority if both are present
source = camera if camera is not None else uploaded

if source is not None:
    image = Image.open(source).convert("RGB")

    col_img, col_res = st.columns([1, 1.2], gap="large")

    with col_img:
        st.image(image, caption="Input Image", use_container_width=True)

    # Prediction runs automatically, no button needed
    with col_res:
        with st.spinner("Analyzing image..."):
            preds = predict(model, image)

        order = np.argsort(preds)[::-1]
        best = order[0]
        flower_name = str(classes[best])
        confidence = float(preds[best]) * 100
        emoji = FLOWER_EMOJI.get(flower_name, "🪷")

        st.success(f"### {emoji} Prediction: **{flower_name.capitalize()}**")
        st.metric("Confidence", f"{confidence:.2f}%")
        st.progress(min(int(confidence), 100))

        if confidence < threshold:
            st.warning(
                "Low confidence. Try a clearer, closer photo with the flower "
                "centered."
            )

    # Top-K probabilities chart
    st.subheader(f"📊 Top {top_k} Predictions")
    top_idx = order[:top_k]
    df = pd.DataFrame(
        {
            "Flower": [
                f"{FLOWER_EMOJI.get(str(classes[i]), '🪷')} {str(classes[i]).capitalize()}"
                for i in top_idx
            ],
            "Probability (%)": [float(preds[i]) * 100 for i in top_idx],
        }
    )
    st.bar_chart(df, x="Flower", y="Probability (%)", horizontal=True)

    with st.expander("See full probability table"):
        full = pd.DataFrame(
            {
                "Flower": [str(c).capitalize() for c in classes],
                "Probability (%)": (preds * 100).round(2),
            }
        ).sort_values("Probability (%)", ascending=False)
        st.dataframe(full, hide_index=True, use_container_width=True)

    # Save to history (avoid duplicate rows on reruns)
    entry = (getattr(source, "name", "camera"), flower_name, round(confidence, 2))
    if not st.session_state.history or st.session_state.history[-1] != entry:
        st.session_state.history.append(entry)

else:
    st.info("👆 Upload an image or take a photo to get a prediction.")

# ----------------------------------------------------------------------
# Prediction history
# ----------------------------------------------------------------------
if st.session_state.history:
    st.divider()
    st.subheader("🕘 Prediction History")
    hist_df = pd.DataFrame(
        st.session_state.history, columns=["Image", "Prediction", "Confidence (%)"]
    )
    st.dataframe(hist_df.iloc[::-1], hide_index=True, use_container_width=True)
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()

st.divider()
st.markdown(f"[❤️ Made with love | GitHub]({GITHUB_URL})")
