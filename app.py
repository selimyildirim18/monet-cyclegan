import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from huggingface_hub import hf_hub_download
from PIL import Image
import io

st.set_page_config(page_title="Monet Style Transfer")
st.title("Monet Style Transfer")
st.write("Upload a photo and transform it into a Monet-style painting.")

REPO = "selimyildirim18/MonetCycleGAN"
IMG_SIZE = 256

def resnet_block(x, filters):
    y = layers.Conv2D(filters, 3, padding="same")(x)
    y = layers.ReLU()(y)
    y = layers.Conv2D(filters, 3, padding="same")(y)
    return layers.Add()([x, y])

def build_generator():
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(64, 7, padding="same")(inp)
    x = layers.ReLU()(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same")(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(256, 3, strides=2, padding="same")(x)
    x = layers.ReLU()(x)
    for _ in range(6):
        x = resnet_block(x, 256)
    x = layers.Conv2DTranspose(128, 3, strides=2, padding="same")(x)
    x = layers.ReLU()(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(x)
    x = layers.ReLU()(x)
    out = layers.Conv2D(3, 7, padding="same", activation="tanh")(x)
    return keras.Model(inp, out)

@st.cache_resource
def load_model():
    try:
        weights_path = hf_hub_download(
            repo_id=REPO,
            filename="generator_weights.weights.h5"
        )
        G = build_generator()
        G.build((None, IMG_SIZE, IMG_SIZE, 3))
        G.load_weights(weights_path)
        return G
    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None

with st.spinner("Loading model..."):
    G = load_model()

def preprocess(img_pil: Image.Image):
    img = img_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32)
    arr = (arr / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)

def postprocess(tensor):
    img = (tensor[0] + 1.0) * 127.5
    img = np.clip(img, 0, 255).astype(np.uint8)
    return Image.fromarray(img)

if G is not None:
    uploaded = st.file_uploader("Upload a photo", type=["png", "jpg", "jpeg"])

    if uploaded:
        img_pil = Image.open(uploaded)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Photo")
            st.image(img_pil, use_container_width=True)

        with st.spinner("Generating Monet style..."):
            x = preprocess(img_pil)
            fake = G(x, training=False).numpy()
            res = postprocess(fake)

        with col2:
            st.subheader("Monet Style")
            st.image(res, use_container_width=True)

        buf = io.BytesIO()
        res.save(buf, format="PNG")
        buf.seek(0)
        st.download_button(
            "Download Monet Image",
            buf,
            file_name="monet_style.png",
            mime="image/png"
        )
