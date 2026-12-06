import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import SegformerConfig, SegformerForSemanticSegmentation

# ================== EDIT THESE TWO LINES ==================
HF_REPO_ID = "24f3004299/surface-defect-segformer"  # the repo printed by your upload cell
HF_FILENAME = "segformer_b4_fp16.pth"
# ==========================================================

HEIGHT, WIDTH = 128, 800
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {  # RGB, same colours as the notebook's EDA plots
    "defect_a": (255, 0, 0),
    "defect_b": (0, 255, 0),
    "defect_c": (0, 0, 255),
    "defect_d": (255, 255, 0),
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

st.set_page_config(page_title="Surface Defect Detector", layout="wide")


@st.cache_resource(show_spinner="Loading model (first run downloads the weights)...")
def load_model():
    # Build the architecture from config only, then load our fine-tuned weights.
    config = SegformerConfig.from_pretrained("nvidia/segformer-b4-finetuned-ade-512-512")
    config.num_labels = 4
    model = SegformerForSemanticSegmentation(config)

    path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
    state = torch.load(path, map_location="cpu")
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict(model, pil_img):
    img = pil_img.convert("RGB").resize((WIDTH, HEIGHT))
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    x = ((x - MEAN) / STD).unsqueeze(0)
    logits = model(pixel_values=x).logits
    logits = F.interpolate(logits, size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)
    return torch.sigmoid(logits)[0].numpy(), np.array(img)  # (4,H,W), (H,W,3)


def overlay(base, masks, alpha=0.45):
    out = base.astype(np.float32).copy()
    for i, name in enumerate(DEFECTS):
        m = masks[i].astype(bool)
        if m.any():
            color = np.array(COLORS[name], dtype=np.float32)
            out[m] = (1 - alpha) * out[m] + alpha * color
    return out.astype(np.uint8)


# ---------------- UI ----------------
st.title("Industrial Surface Defect Detection")
st.caption("SegFormer-B4 fine-tuned for 4 defect types (multi-label segmentation).")

with st.sidebar:
    st.header("Post-processing")
    threshold = st.slider("Probability threshold", 0.1, 0.9, 0.5, 0.05)
    min_area = st.slider("Minimum mask area (pixels)", 0, 500, 100, 10)
    st.markdown("**Legend**")
    for name, c in COLORS.items():
        st.markdown(
            f"<span style='display:inline-block;width:12px;height:12px;"
            f"background:rgb{c};margin-right:6px'></span>{name}",
            unsafe_allow_html=True,
        )

model = load_model()
file = st.file_uploader(
    "Upload a surface image (JPG/PNG, ideally 800x128)", type=["jpg", "jpeg", "png"]
)

if file is not None:
    probs, base = predict(model, Image.open(file))
    masks = (probs > threshold).astype(np.uint8)
    for i in range(4):
        if masks[i].sum() < min_area:
            masks[i] = 0  # same rule as the notebook's submission step

    st.subheader("Original")
    st.image(base, use_container_width=True)
    st.subheader("Prediction overlay")
    st.image(overlay(base, masks), use_container_width=True)

    st.subheader("Per-defect summary")
    cols = st.columns(4)
    for i, name in enumerate(DEFECTS):
        px = int(masks[i].sum())
        cols[i].metric(name, "Detected" if px else "None", f"{px} px")

    with st.expander("Probability maps"):
        for i, name in enumerate(DEFECTS):
            st.caption(name)
            st.image((probs[i] * 255).astype(np.uint8), use_container_width=True)
else:
    st.info("Upload an image to run the model.")