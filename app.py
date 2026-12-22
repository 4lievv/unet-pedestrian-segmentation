import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = 128
WEIGHTS_PATH = "unet_weights_f16.npz"
SAMPLE_DIR = "sample_images"
OVERLAY_COLOR = (255, 0, 0)

TEST_METRICS = {
    "Mean Dice (per image)": "0.6786 ± 0.1550",
    "Mean IoU (per image)": "0.5326 ± 0.1646",
    "Pooled Dice (all test pixels)": "0.6801",
    "Pooled IoU (all test pixels)": "0.5153",
    "Pixel accuracy": "0.8895",
    "Test images": "27 (of 170 total, 70/15/15 split)",
}

st.set_page_config(page_title="U-Net Pedestrian Segmentation", page_icon="🧍", layout="wide")


def conv_block(x, filters):
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu", kernel_initializer="he_normal")(x)
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu", kernel_initializer="he_normal")(x)
    return x


def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = tf.keras.layers.Input(shape=input_shape)

    c1 = conv_block(inputs, 32)
    p1 = tf.keras.layers.MaxPooling2D((2, 2))(c1)
    c2 = conv_block(p1, 64)
    p2 = tf.keras.layers.MaxPooling2D((2, 2))(c2)
    c3 = conv_block(p2, 128)
    p3 = tf.keras.layers.MaxPooling2D((2, 2))(c3)
    c4 = conv_block(p3, 256)
    p4 = tf.keras.layers.MaxPooling2D((2, 2))(c4)

    b = conv_block(p4, 512)

    u4 = tf.keras.layers.Conv2DTranspose(256, 2, strides=2, padding="same")(b)
    u4 = tf.keras.layers.Concatenate()([u4, c4])
    d4 = conv_block(u4, 256)

    u3 = tf.keras.layers.Conv2DTranspose(128, 2, strides=2, padding="same")(d4)
    u3 = tf.keras.layers.Concatenate()([u3, c3])
    d3 = conv_block(u3, 128)

    u2 = tf.keras.layers.Conv2DTranspose(64, 2, strides=2, padding="same")(d3)
    u2 = tf.keras.layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 64)

    u1 = tf.keras.layers.Conv2DTranspose(32, 2, strides=2, padding="same")(d2)
    u1 = tf.keras.layers.Concatenate()([u1, c1])
    d1 = conv_block(u1, 32)

    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(d1)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="U-Net")


@st.cache_resource
def load_model():
    model = build_unet()
    loaded = np.load(WEIGHTS_PATH)
    weights = [loaded[f"arr_{i}"].astype(np.float32) for i in range(len(loaded.files))]
    model.set_weights(weights)
    return model


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_mask(model, image: Image.Image) -> np.ndarray:
    x = preprocess(image)
    return model.predict(x, verbose=0)[0, ..., 0]


def dice_iou(y_true, y_pred, threshold=0.5, eps=1e-7):
    y_true = (y_true > 0.5).astype(np.float32)
    y_pred = (y_pred >= threshold).astype(np.float32)
    intersection = np.sum(y_true * y_pred)
    total = np.sum(y_true) + np.sum(y_pred)
    union = np.sum(np.maximum(y_true, y_pred))
    dice = (2.0 * intersection + eps) / (total + eps)
    iou = (intersection + eps) / (union + eps)
    return dice, iou


def mask_image(mask01: np.ndarray) -> Image.Image:
    return Image.fromarray((mask01 * 255).astype(np.uint8))


def make_overlay(base_rgb_uint8: np.ndarray, mask01: np.ndarray, alpha=0.5, color=OVERLAY_COLOR) -> Image.Image:
    mask_bool = mask01.astype(bool)
    color_layer = np.zeros_like(base_rgb_uint8)
    color_layer[..., 0], color_layer[..., 1], color_layer[..., 2] = color
    blended = (base_rgb_uint8.astype(np.float32) * (1 - alpha) + color_layer.astype(np.float32) * alpha)
    out = np.where(mask_bool[..., None], blended, base_rgb_uint8).astype(np.uint8)
    return Image.fromarray(out)


st.title("🧍 U-Net Pedestrian Segmentation")
st.caption(
    "Binary semantic segmentation (pedestrian vs. background) with a compact U-Net "
    "(encoder-decoder with skip connections), trained from scratch on the Penn-Fudan "
    "Pedestrian dataset. The model runs in this app's own backend (not in your browser)."
)

with st.sidebar:
    st.header("About this model")
    st.write(
        "Trained for 30 epochs on 118 training images (128×128 input), evaluated on a "
        "held-out test set of 27 images never seen during training or model selection."
    )
    st.subheader("Test-set performance")
    for k, v in TEST_METRICS.items():
        st.metric(k, v)
    st.caption(
        "Note: Dice/IoU in the 0.5-0.7 range is expected for a compact U-Net trained "
        "from scratch on only 170 images with no data augmentation — see the project "
        "notebook's Discussion section for a full error analysis."
    )

model = load_model()

sample_names = sorted({f.rsplit(".", 1)[0] for f in os.listdir(SAMPLE_DIR) if not f.endswith("_mask.png")})

if "selected_sample" not in st.session_state:
    st.session_state.selected_sample = sample_names[0]

st.subheader("1. Choose a sample test image")
thumb_cols = st.columns(len(sample_names))
for col, name in zip(thumb_cols, sample_names):
    with col:
        st.image(os.path.join(SAMPLE_DIR, f"{name}.png"), use_container_width=True)
        is_selected = st.session_state.selected_sample == name
        if st.button("Selected ✓" if is_selected else "Select", key=f"btn_{name}", type="primary" if is_selected else "secondary"):
            st.session_state.selected_sample = name
            st.rerun()

st.subheader("2. Or upload your own image")
col_u1, col_u2 = st.columns(2)
with col_u1:
    uploaded_image = st.file_uploader("Street image", type=["jpg", "jpeg", "png"], key="own_image")
with col_u2:
    uploaded_mask = st.file_uploader("Ground-truth mask (optional)", type=["jpg", "jpeg", "png"], key="own_mask")

threshold = st.slider("Prediction threshold", 0.0, 1.0, 0.5, 0.05)

if uploaded_image is not None:
    image = Image.open(uploaded_image)
    gt_mask = None
    if uploaded_mask is not None:
        gt_mask = np.array(
            Image.open(uploaded_mask).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), dtype=np.float32
        ) / 255.0
        gt_mask = (gt_mask > 0.5).astype(np.float32)
else:
    name = st.session_state.selected_sample
    image = Image.open(os.path.join(SAMPLE_DIR, f"{name}.png"))
    gt_mask = np.array(
        Image.open(os.path.join(SAMPLE_DIR, f"{name}_mask.png")).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST),
        dtype=np.float32,
    ) / 255.0
    gt_mask = (gt_mask > 0.5).astype(np.float32)

prob = predict_mask(model, image)
pred_binary = (prob >= threshold).astype(np.float32)
base_rgb = np.array(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
overlay_img = make_overlay(base_rgb, pred_binary)
pedestrian_area_pct = pred_binary.mean() * 100

if gt_mask is not None:
    d, j = dice_iou(gt_mask, prob, threshold=threshold)
    st.info(f"Pedestrian area: {pedestrian_area_pct:.1f}%  |  Dice: {d:.3f}  |  IoU: {j:.3f}")
else:
    st.info(f"Pedestrian area: {pedestrian_area_pct:.1f}%  |  No ground-truth mask, so Dice and IoU are not calculated.")

cols = st.columns(4) if gt_mask is not None else st.columns(3)

cols[0].image(base_rgb, caption="Original image", use_container_width=True)
if gt_mask is not None:
    cols[1].image(mask_image(gt_mask), caption="Ground truth", use_container_width=True)
    cols[2].image(mask_image(pred_binary), caption="U-Net prediction", use_container_width=True)
    cols[3].image(overlay_img, caption="Overlay", use_container_width=True)
else:
    cols[1].image(mask_image(pred_binary), caption="U-Net prediction", use_container_width=True)
    cols[2].image(overlay_img, caption="Overlay", use_container_width=True)
