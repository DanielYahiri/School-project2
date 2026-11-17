"""Application Streamlit : classification d'une fève de cacao.  Lancement : streamlit run app/app.py"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import streamlit as st
from PIL import Image

from src.colorspaces import convert
from src.config import CLASSES, IMG_SIZE, MODELS

MODEL_PATH = MODELS / "best_model.pt"


def predict(img):
    """-> probabilités (3,). À brancher sur le modèle final."""
    raise NotImplementedError


st.title("Classification des fèves de cacao")
f = st.file_uploader("Image (JPG / PNG)", type=["jpg", "jpeg", "png"])

if f:
    img = np.asarray(Image.open(f).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
    cols = st.columns(3)
    for col, s in zip(cols, ["RGB", "HSV", "LAB"]):
        col.image(convert(img, s), caption=s, width=150)

    if not MODEL_PATH.exists():
        st.warning(f"Modèle introuvable : {MODEL_PATH.name}")
    else:
        p = predict(img)
        st.subheader(f"Catégorie prédite : {CLASSES[int(np.argmax(p))].title()}")
        st.bar_chart({c.title(): float(v) for c, v in zip(CLASSES, p)})
