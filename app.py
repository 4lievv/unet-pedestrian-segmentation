import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = 128
WEIGHTS_PATH = "unet_weights_f16.npz"
SAMPLE_DIR = "sample_images"

TEST_METRICS = {
    "Mean Dice (per image)": "0.6786 ± 0.1550",
    "Mean IoU (per image)": "0.5326 ± 0.1646",
    "Pooled Dice (all test pixels)": "0.6801",
    "Pooled IoU (all test pixels)": "0.5153",
    "Pixel accuracy": "0.8895",
    "Test images": "27 (of 170 total, 70/15/15 split)",
}

st.set_page_config(page_title="U-Net Pedestrian Segmentation", page_icon="🧍", layout="centered")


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
    prob = model.predict(x, verbose=0)[0, ..., 0]
    return prob


def dice_iou(y_true, y_pred, threshold=0.5, eps=1e-7):
    y_true = (y_true > 0.5).astype(np.float32)
    y_pred = (y_pred >= threshold).astype(np.float32)
    intersection = np.sum(y_true * y_pred)
    total = np.sum(y_true) + np.sum(y_pred)
    union = np.sum(np.maximum(y_true, y_pred))
    dice = (2.0 * intersection + eps) / (total + eps)
    iou = (intersection + eps) / (union + eps)
    return dice, iou


def mask_to_display(prob: np.ndarray, threshold: float) -> Image.Image:
    binary = (prob >= threshold).astype(np.uint8) * 255
    return Image.fromarray(binary)


st.title("🧍 U-Net Pedestrian Segmentation")
st.caption(
    "Binary semantic segmentation (pedestrian vs. background) with a compact U-Net "
    "(encoder-decoder with skip connections), trained from scratch on the Penn-Fudan "
    "Pedestrian dataset."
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

threshold = st.slider("Prediction threshold", 0.0, 1.0, 0.5, 0.05)

sample_names = sorted({f.split(".")[0] for f in os.listdir(SAMPLE_DIR) if not f.endswith("_mask.png")})
options = ["Upload my own image"] + [f"Sample: {n}" for n in sample_names]
choice = st.selectbox("Choose an image to segment", options)

if choice == "Upload my own image":
    uploaded = st.file_uploader("Upload a street photo with a pedestrian", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image = Image.open(uploaded)
        gt_mask = None
    else:
        image = None
        gt_mask = None
else:
    name = choice.replace("Sample: ", "")
    image = Image.open(os.path.join(SAMPLE_DIR, f"{name}.png"))
    gt_path = os.path.join(SAMPLE_DIR, f"{name}_mask.png")
    gt_mask = np.array(Image.open(gt_path).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), dtype=np.float32) / 255.0

if image is not None:
    prob = predict_mask(model, image)
    pred_display = mask_to_display(prob, threshold)

    if gt_mask is not None:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(image.resize((IMG_SIZE, IMG_SIZE)), caption="Original (resized to 128×128)", use_container_width=True)
        with col2:
            st.image((gt_mask * 255).astype(np.uint8), caption="Ground-truth mask", use_container_width=True)
        with col3:
            st.image(pred_display, caption="Predicted mask", use_container_width=True)
        d, j = dice_iou(gt_mask, prob, threshold=threshold)
        st.success(f"This sample — Dice: {d:.3f}  |  IoU: {j:.3f}")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.image(image.resize((IMG_SIZE, IMG_SIZE)), caption="Original (resized to 128×128)", use_container_width=True)
        with col2:
            st.image(pred_display, caption="Predicted mask", use_container_width=True)
        st.info("No ground truth available for uploaded images — only the prediction is shown.")
else:
    st.info("Pick a sample image above, or upload your own street photo with a pedestrian.")
