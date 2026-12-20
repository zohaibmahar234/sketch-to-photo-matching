"""
Streamlit demo for Streamlit Community Cloud. Upload a sketch and a small
gallery of candidate photos; ranks the gallery by similarity to the sketch.

Needs `dual_encoder.pt` (from `python src/train.py --data_root ... --out
dual_encoder.pt`) committed to this repo, next to this file. See README's
"Deploy" section.
"""
import os
import sys

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from model import DualEncoder  # noqa: E402

MODEL_PATH = "dual_encoder.pt"
SIZE = 160

st.set_page_config(page_title="Match a Police Sketch to a Suspect Photo")
st.title("Match a Police Sketch to a Suspect Photo")
st.write(
    "Two InceptionResnetV1 encoders fine-tuned with InfoNCE on CUFS. Upload a "
    "sketch and a small gallery of candidate photos — the gallery gets ranked "
    "by how closely each photo matches the sketch."
)


@st.cache_resource
def load_model():
    model = DualEncoder(embed_dim=512)
    loaded = False
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=False))
        loaded = True
    model.eval()
    return model, loaded


def to_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB").resize((SIZE, SIZE))
    arr = np.asarray(img).astype(np.float32)
    arr = (arr / 127.5) - 1.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).float().unsqueeze(0)


model, model_loaded = load_model()
if not model_loaded:
    st.warning(
        "No trained dual_encoder.pt found in this repo yet — train with "
        "src/train.py and commit dual_encoder.pt next to this file."
    )

sketch_file = st.file_uploader("Sketch", type=["jpg", "jpeg", "png"])
gallery_files = st.file_uploader("Candidate photos (gallery to search)",
                                  type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if sketch_file is not None and gallery_files and st.button("Find best matches"):
    with st.spinner("Comparing..."):
        sketch = Image.open(sketch_file)
        with torch.no_grad():
            s_emb = F.normalize(model.encode_sketch(to_tensor(sketch)), dim=-1)
            results = []
            for f in gallery_files:
                photo = Image.open(f)
                p_emb = F.normalize(model.encode_photo(to_tensor(photo)), dim=-1)
                sim = float((s_emb @ p_emb.T).item())
                results.append((f.name, sim))
        results.sort(key=lambda r: r[1], reverse=True)

    st.subheader("Ranked matches (best first)")
    for i, (name, sim) in enumerate(results):
        st.write(f"{i+1}. **{name}** — similarity: {sim:.3f}")
