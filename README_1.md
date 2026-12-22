# U-Net Pedestrian Segmentation

Live demo for Lab Assignment 4 — "U-Net Architecture and Keras Implementation: Binary
Semantic Segmentation". A compact U-Net (encoder-decoder with skip connections) trained
from scratch on the Penn-Fudan Pedestrian dataset for binary (pedestrian vs. background)
semantic segmentation.

**Test-set performance (27 held-out test images, never used in training/validation):**

| Metric | Value |
|---|---|
| Mean Dice (per image) | 0.6786 ± 0.1550 |
| Mean IoU (per image) | 0.5326 ± 0.1646 |
| Pooled Dice (all test pixels) | 0.6801 |
| Pooled IoU (all test pixels) | 0.5153 |
| Pixel accuracy | 0.8895 |

**Live app:** _add Streamlit Cloud URL here after deploying_

The app includes 5 bundled sample test images (with ground-truth masks, for an instant
Dice/IoU readout) and also accepts your own uploaded photos.

## Files

- `app.py` — Streamlit app (rebuilds the U-Net architecture, loads float16 weights)
- `unet_weights_f16.npz` — trained weights, float16-quantized to fit GitHub's web-upload
  size limit (visually identical predictions to the full-precision model — verified:
  99.99% mask agreement, max probability difference 0.0007)
- `sample_images/` — 5 real test-set images + their ground-truth masks
- `requirements.txt` — Python dependencies
